"""Separate numerical query-batch variation from small-sample AUC variation.

    RUNNER=study_selective_stability GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a109_batch
    python scripts/study_selective_stability.py --name a109_batch --summary st109_batch

A frozen fit is called on all validation queries, the exact 64-row timing
slice, a permutation and several singletons. The small-sample sensitivity
analysis reuses the full-batch probabilities without any new fitting.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

import eval_clf as bench
from _selective_splits import LONGDEV
from benchmark_selective_scale import OFFICIAL, RESULTS, _new, _resolve, _tables


# ---- Frozen support, changing query shape
LOGS = Path("/data/yzk/tabicl/logs/selective")
GRID = (
    ("amp", "kv/1/0"), ("amp", "t1_kv_first/1/0"),
    ("amp", "a1_guided_inputidx_4096_first/1/f25"), ("amp", "a1_guided_inputkv_4096_first/1/f25"),
    ("fp32", "t1_kv_fp32/1/0"), ("fp32", "a1_guided_inputidx_4096_fp32/1/f25"),
)


def _indices(y: np.ndarray, seed: int, size: int) -> np.ndarray:
    return bench._subsample(np.arange(len(y)), y, 64, seed + 1 + size * 7919)


def _measure(args: argparse.Namespace, name: str) -> list[dict]:
    split, train, labels, queries, y, _, _ = next(_tables(args, dict(dataset=name)))
    all_classes = np.unique(np.concatenate((labels, y)))
    seed = bench._seed(name, 0)
    subsets = [_indices(y, seed, j) for j in range(args.draws)]
    subset = subsets[0]
    order = np.random.default_rng(seed).permutation(len(subset))
    counts = np.unique(y[subset], return_counts=True)[1]
    data = []
    for precision, spec in GRID:
        method, cfg = _resolve(args, spec, len(labels), precision)
        clf = _new(method, cfg, bench._seed(name, split, 17)).fit(train, labels)
        full = clf.predict_proba(queries)
        batch = clf.predict_proba(queries.iloc[subset])
        perm = clf.predict_proba(queries.iloc[subset[order]])[np.argsort(order)]
        one = np.concatenate([clf.predict_proba(queries.iloc[[row]]) for row in subset[:8]])
        if not all(np.isfinite(a).all() for a in (full, batch, perm, one)):
            raise ValueError("Nonfinite probability")
        diff = np.abs(full[subset] - batch)

        def score(target: np.ndarray, pred: np.ndarray) -> float:
            return bench.metrics(target, clf.classes_, pred, all_classes)["auc"]

        auc = score(y, full)
        small = score(y[subset], batch)
        for j, ids in enumerate(subsets):
            data.append(dict(
                dataset=name, precision=precision, point=spec, draw=j, n=len(labels), q=len(y),
                full_auc=auc, subset_auc=small, sampled_auc=score(y[ids], full[ids]),
                min_class=int(counts.min()), classes_present=len(counts),
                delta_max=float(diff.max()), delta_mean=float(diff.mean()),
                delta_perm=float(np.abs(perm - batch).max()), delta_one=float(np.abs(one - batch[:8]).max()),
                changed=int((batch.argmax(1) != full[subset].argmax(1)).sum()),
            ))
        print(name, spec, auc, small, float(diff.max()), flush=True)
        del clf
    return data


# ---- Aggregate identities only, no query-level labeled output is saved
def _summarize(args: argparse.Namespace) -> None:
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete batch audit")
    raw = pd.concat([pd.read_csv(p) for p in sorted((RESULTS / args.name).glob("audit_*.csv"))])
    if (set(raw.dataset) != set(LONGDEV) or set(zip(raw.precision, raw.point)) != set(GRID)
            or raw.duplicated(["dataset", "precision", "point", "draw"]).any()
            or not (raw.groupby(["dataset", "precision", "point"]).size() == args.draws).all()
            or len(raw) != len(LONGDEV) * len(GRID) * args.draws):
        raise ValueError("Incomplete observations")
    result = []
    for (dataset, precision), block in raw.groupby(["dataset", "precision"]):
        ref = block[block.point.str.startswith("t1_kv")].sort_values("draw")
        for point, sub in block.groupby("point"):
            sorted_sub = sub.sort_values("draw")
            obs, base = sorted_sub.iloc[0], ref.iloc[0]
            dif = 100 * (sorted_sub.sampled_auc.to_numpy() - ref.sampled_auc.to_numpy())
            result.append(dict(
                **obs.to_dict(), d_auc=100 * (obs.full_auc - base.full_auc), d_batch=100 * (obs.subset_auc - base.subset_auc),
                d_slice=dif[0], batch_effect=100 * (obs.subset_auc - obs.sampled_auc), average=np.nanmean(dif),
                p05=np.nanquantile(dif, .05), p95=np.nanquantile(dif, .95), finite=int(np.isfinite(dif).sum()),
            ))
    tables = pd.DataFrame(result)
    root = RESULTS / args.summary
    root.mkdir(exist_ok=False)
    tables.to_csv(root / "tables.csv", index=False, mode="x")
    raw.to_csv(root / "draws.csv", index=False, mode="x")
    print("Audited", len(tables), "fitted models and", len(raw), "query subsamples")


def main() -> None:
    """Use the same seed, support splits and preprocessing as the timed estimators."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--summary")
    p.add_argument("--draws", type=int, default=128)
    args = p.parse_args()
    if (not all(re.fullmatch("[a-z0-9_]+", s) for s in (args.name, args.summary or args.name))
            or not 0 <= args.shard < args.shards <= len(LONGDEV) or args.draws < 2):
        p.error("Unexpected run name, shard or query draws")
    if args.summary:
        _summarize(args)
        return
    args.suite, args.ckpt, args.seed, args.target = "longdev", OFFICIAL, 42, 8192
    args.query_cap = args.train_cap = 0
    folder = RESULTS / args.name
    folder.mkdir(exist_ok=True)
    records = []
    for name in LONGDEV[args.shard::args.shards]:
        records.extend(_measure(args, name))
    pd.DataFrame(records).to_csv(folder / f"audit_{args.shard:02d}.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
