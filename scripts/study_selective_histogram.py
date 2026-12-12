"""Measure the full fused fit, including CUDA graph creation and a separate first-use record.

    RUNNER=study_selective_histogram GPUS=3,4,5,6,7 bash scripts/study_selective.sh a145_histogram
    python scripts/study_selective_histogram.py --name a145_histogram --summary st145_histogram

The first-use measurement may include Triton compilation or a local disk cache hit.
Each job uses isolated context managers to switch primitives on the same graph path.
"""

from __future__ import annotations

import argparse
import math
import re
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch.nn import functional as F

import eval_clf as bench
from _selective_splits import LONGDEV
from benchmark_selective_scale import RESULTS, _tables
from study_selective_device import _now, _trial
from study_selective_latency import LOGS, RECIPES
import _selective_histogram as fused
from tabicl._model import _anchor_graph as reference
from tabicl._model._anchor_graph import fit_graph
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_order import reserve


# ---- Matched fresh fits
@torch.no_grad()
def _measure(args: argparse.Namespace, name: str) -> list[dict]:
    split, train, labels, queries, *_ = next(_tables(args, dict(dataset=name)))
    y = LabelEncoder().fit_transform(labels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, x, q = _trial(train, y, queries, "codes")
    target = torch.as_tensor(y, device=x.device, dtype=torch.long)
    seed, c = bench._seed(name, split, 17), len(np.unique(y))
    probes = reserve(len(y), math.ceil(len(y) / 4), seed, 4096, x.device)
    visible = _complement(probes[None], len(y))[0]
    rows = []
    for recipe in args.recipes:
        steps, depth, bins, sample, rate = RECIPES[recipe]
        initial = {}
        modes = ("reference", "route", "split", "fused")
        for rep in range(-1, args.repeats):
            results = {}
            for mode in np.random.default_rng(rep + 124).permutation(modes):
                torch.cuda.reset_peak_memory_stats()
                step = fused.step if mode in ("route", "fused") else reference._step
                split_fn = fused.split if mode in ("split", "fused") else reference._split
                with patch.object(reference, "_step", step), patch.object(reference, "_split", split_fn):
                    t0 = _now()
                    tree = fit_graph(
                        x[visible], target[visible], c, seed, (steps,), depth, bins, 16, sample, 3., rate, stable=True,
                    )
                    t1 = _now()
                prob = tree.retrieve(x[probes])[..., -1]
                pred = tree.retrieve(q)[..., -1]
                t2 = _now()
                loss = F.cross_entropy(prob, target[probes])
                results[mode] = (pred.softmax(1), float(loss), (t1 - t0) * 1000, (t2 - t1) * 1000)
            for mode, (pred, loss, fit, read) in results.items():
                if mode not in initial:
                    initial[mode] = pred
                eager = results["reference"]
                diff = (pred - eager[0]).abs()
                repeat = (pred - initial[mode]).abs()
                comparator = results["reference"]
                rows.append(dict(
                    dataset=name, method=recipe, mode=mode, rep=rep, fit_ms=fit, speed=comparator[2] / fit,
                    read_ms=read, loss=loss, d_loss=loss - comparator[1], max_diff=float(diff.max()),
                    mean_diff=float(diff.mean()), max_repeat=float(repeat.max()), mean_repeat=float(repeat.mean()),
                    mean_reference=float((pred - comparator[0]).abs().mean()),
                ))
    print(name, rows[-1], flush=True)
    return rows


def _summarize(args: argparse.Namespace) -> None:
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete graph benchmark")
    raw = pd.concat([pd.read_csv(p) for p in sorted((RESULTS / args.name).glob("precision_*.csv"))])
    keys = ["dataset", "method", "mode", "rep"]
    modes = ("reference", "route", "split", "fused")
    grid = pd.MultiIndex.from_product([LONGDEV, args.recipes, modes, range(-1, args.repeats)], names=keys)
    if (not grid.sort_values().equals(raw.set_index(keys).index.sort_values())
            or not np.isfinite(raw.select_dtypes("number")).all().all()):
        raise ValueError("Incomplete observations")
    tables = raw[raw.rep >= 0].groupby(["dataset", "method", "mode"], as_index=False).median(numeric_only=True)
    summary = tables.groupby(["method", "mode"], as_index=False).mean(numeric_only=True)
    root = RESULTS / args.summary
    root.mkdir(exist_ok=False)
    for key, data in (("tables", tables), ("runs", raw), ("summary", summary)):
        data.to_csv(root / (key + ".csv"), index=False, mode="x")
    print("Audited", len(raw), "matched tree fits including first use")


def main() -> None:
    """Measure the complete graph setup every time, including the warmup tree."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--summary")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--recipes", nargs="+", choices=list(RECIPES), default=["low", "deep", "wide", "long"])
    args = p.parse_args()
    if (not all(re.fullmatch("[a-z0-9_]+", s) for s in (args.name, args.summary or args.name))
            or not 0 <= args.shard < args.shards <= len(LONGDEV) or args.repeats < 1):
        p.error("Invalid graph benchmark settings")
    if args.summary:
        _summarize(args)
        return
    args.suite, args.seed, args.query_cap, args.train_cap = "longdev", 42, 0, 0
    folder = RESULTS / args.name
    folder.mkdir(exist_ok=True)
    records = []
    for name in LONGDEV[args.shard::args.shards]:
        records.extend(_measure(args, name))
    pd.DataFrame(records).to_csv(folder / f"precision_{args.shard:02d}.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
