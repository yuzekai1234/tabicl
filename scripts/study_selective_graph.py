"""Compare table-local CUDA graph replay with eager tree construction on A800.

    RUNNER=study_selective_graph GPUS=0 bash scripts/study_selective.sh a138_graph
    python scripts/study_selective_graph.py --name a138_graph --summary st138_graph

Every timed call starts from fresh fitted input tables. Nothing is compiled
or cached across fits. Probe scores are entirely support-side diagnostics.
"""

from __future__ import annotations

import argparse
import math
import re
import warnings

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
from tabicl._model._anchor_boost import ResidualTables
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
        for rep in range(-1, args.repeats):
            methods = {"graph": fit_graph, "eager": ResidualTables.fit}
            results = {}
            for mode in np.random.default_rng(rep + 124).permutation(list(methods)):
                torch.cuda.reset_peak_memory_stats()
                t0 = _now()
                tree = methods[mode](
                    x[visible], target[visible], c, seed, (steps,), depth, bins, 16, sample, 3., rate,
                )
                t1 = _now()
                prob = tree.retrieve(x[probes])[..., -1]
                pred = tree.retrieve(q)[..., -1]
                t2 = _now()
                loss = F.cross_entropy(prob, target[probes])
                results[mode] = (pred.softmax(1), float(loss), (t1 - t0) * 1000,
                                 (t2 - t1) * 1000, torch.cuda.max_memory_allocated() / 2**20)
            if rep < 0:
                continue
            a, b = results["graph"], results["eager"]
            diff = (a[0] - b[0]).abs()
            rows.append(dict(
                dataset=name, method=recipe, rep=rep, n=len(x), q=len(q), classes=c, loss=a[1], d_loss=a[1] - b[1],
                graph_ms=a[2], eager_ms=b[2], speed=b[2] / a[2], read_ms=a[3], peak_mib=a[4], eager_peak=b[4],
                max_error=float(diff.max()), mean_error=float(diff.mean()),
            ))
    print(name, rows[-1], flush=True)
    return rows


def _summarize(args: argparse.Namespace) -> None:
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete graph benchmark")
    raw = pd.concat([pd.read_csv(p) for p in sorted((RESULTS / args.name).glob("graph_*.csv"))])
    keys = ["dataset", "method", "rep"]
    grid = pd.MultiIndex.from_product([LONGDEV, args.recipes, range(args.repeats)], names=keys)
    if (not grid.sort_values().equals(raw.set_index(keys).index.sort_values())
            or not np.isfinite(raw.select_dtypes("number")).all().all()):
        raise ValueError("Incomplete observations")
    tables = raw.groupby(["dataset", "method"], as_index=False).median(numeric_only=True)
    summary = tables.groupby("method", as_index=False).mean(numeric_only=True)
    root = RESULTS / args.summary
    root.mkdir(exist_ok=False)
    for key, data in (("tables", tables), ("runs", raw), ("summary", summary)):
        data.to_csv(root / (key + ".csv"), index=False, mode="x")
    print("Audited", len(raw), "graph fits and their matched eager controls")


def main() -> None:
    """Measure the complete graph setup every time, including the warmup tree."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--summary")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--recipes", nargs="+", choices=list(RECIPES), default=["low", "deep", "wide"])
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
    pd.DataFrame(records).to_csv(folder / f"graph_{args.shard:02d}.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
