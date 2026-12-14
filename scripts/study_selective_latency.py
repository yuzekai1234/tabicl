"""Measure support-only memory setup and marginal lookup time without an ICL pass.

    RUNNER=study_selective_latency GPUS=3,4,5,6,7 bash scripts/study_selective.sh a137_latency
    python scripts/study_selective_latency.py --name a137_latency --summary st137_latency

Use full longdev feature matrices but never access validation labels for
parameter selection. A single train-side probe sample controls the log
score. This is not a wall-clock speedup for a neural predictor.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from torch import Tensor
from torch.nn import functional as F

import eval_clf as bench
from _selective_splits import LONGDEV
from benchmark_selective_scale import RESULTS, _tables
from study_selective_device import _now, _trial
from tabicl._model._anchor_boost import ResidualTables
from tabicl._model._anchor_leaf import replay
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_policy import AnchorPlan


# ---- Support cost at multiple tree budgets
LOGS = Path("/data/yzk/tabicl/logs/selective")
RECIPES = {
    "tiny": (8, 4, 16, 4096, .45),
    "low": (16, 6, 32, 8192, .35),
    "base": (32, 5, 32, 8192, .35),
    "deep": (48, 7, 64, 16384, .25),
    "wide": (32, 8, 128, 16384, .30),
    "long": (96, 7, 64, 16384, .20),
}


def _one(
    x: Tensor, y: Tensor, c: int, ids: Tensor, probes: Tensor, visible: Tensor,
    query: Tensor, seed: int, name: str,
) -> dict:
    steps, depth, bins, sample, rate = RECIPES[name]
    torch.cuda.reset_peak_memory_stats()
    t0 = _now()
    tree = ResidualTables.fit(
        x[visible], y[visible], c, seed, stages=(steps,), depth=depth, bins=bins, sample=sample, rate=rate,
    )
    t1 = _now()
    probe = tree.retrieve(x[probes])[..., -1]
    t2 = _now()
    pred = tree.retrieve(query)
    t3 = _now()
    shared = replay(tree, x[ids], y[ids], 3., rate)
    t4 = _now()
    aligned = shared.retrieve(x[probes])[..., -1]
    if not (torch.isfinite(pred).all() and torch.isfinite(aligned).all()):
        raise ValueError("Non-finite lookup output")
    return dict(
        trees=steps, depth=depth, fit_ms=(t1 - t0) * 1000, probe_ms=(t2 - t1) * 1000,
        query_ms=(t3 - t2) * 1000, total_ms=(t3 - t0) * 1000, replay_ms=(t4 - t3) * 1000,
        loss=float(F.cross_entropy(probe, y[probes])), aligned_loss=float(F.cross_entropy(aligned, y[probes])),
        gain=float(F.cross_entropy(aligned, y[probes]) - F.cross_entropy(probe, y[probes])),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        size_kib=sum(t.numel() * t.element_size() for t in tree.tensors()) / 1024,
    )


@torch.no_grad()
def _measure(args: argparse.Namespace, name: str) -> list[dict]:
    split, train, labels, queries, *_ = next(_tables(args, dict(dataset=name)))
    y = LabelEncoder().fit_transform(labels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, x, q = _trial(train, y, queries, "codes")
    target = torch.as_tensor(y, device=x.device, dtype=torch.long)
    seed, c = bench._seed(name, split, 17), len(np.unique(y))
    plan = AnchorPlan.build(x, target.float(), c, math.ceil(len(y) / 4), seed, 4096, "guided", 2048)
    visible = _complement(plan.probes[None], len(y))[0]
    rows = []
    for rep in range(-1, args.repeats):
        for mode in np.random.default_rng(rep + 65).permutation(list(RECIPES)):
            stats = _one(x, target, c, plan.ids, plan.probes, visible, q, seed, mode)
            if rep >= 0:
                rows.append(dict(dataset=name, method=mode, rep=rep, n=len(x), q=len(q), classes=c, **stats))
    print(name, rows[-1], flush=True)
    return rows


# ---- Diagnostic only
def _summarize(args: argparse.Namespace) -> None:
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete latency audit")
    raw = pd.concat([pd.read_csv(p) for p in sorted((RESULTS / args.name).glob("latency_*.csv"))])
    keys = ["dataset", "method", "rep"]
    grid = pd.MultiIndex.from_product([LONGDEV, list(RECIPES), range(args.repeats)], names=keys)
    if (not grid.sort_values().equals(raw.set_index(keys).index.sort_values())
            or not np.isfinite(raw.select_dtypes("number")).all().all()):
        raise ValueError("Incomplete observations")
    tables = raw.groupby(["dataset", "method"], as_index=False).median(numeric_only=True)
    summary = tables.groupby("method", as_index=False).mean(numeric_only=True)
    root = RESULTS / args.summary
    root.mkdir(exist_ok=False)
    for key, data in (("tables", tables), ("runs", raw), ("summary", summary)):
        data.to_csv(root / (key + ".csv"), index=False, mode="x")
    print("Audited", len(raw), "support-side lookups")


def main() -> None:
    """Run on A800 or validate the recorded support costs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--summary")
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if (not all(re.fullmatch("[a-z0-9_]+", s) for s in (args.name, args.summary or args.name))
            or not 0 <= args.shard < args.shards <= len(LONGDEV) or args.repeats < 1):
        p.error("Invalid latency grid")
    if args.summary:
        _summarize(args)
        return
    args.suite, args.seed, args.query_cap, args.train_cap = "longdev", 42, 0, 0
    folder = RESULTS / args.name
    folder.mkdir(exist_ok=True)
    records = []
    for name in LONGDEV[args.shard::args.shards]:
        records.extend(_measure(args, name))
    pd.DataFrame(records).to_csv(folder / f"latency_{args.shard:02d}.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
