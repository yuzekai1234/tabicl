"""Dry-run the bounding shapes without accessing any benchmark features or test labels.

    RUNNER=study_selective_stress GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a179_stress

Pass --structured for string categories, equal keys with conflicting labels,
query-only levels and classes that occur only a handful of times.
For full and sampled views without probes, e.g. add
    --all_views --points dense/4/0 av_first/4/0 am_sample_paired_4096_first/4/bp625
to verify the aggregate support and query slots, counting every repeated visit.
Checks resource limits only. Random inputs are regenerated identically for
each method and never treated as evidence of prediction quality or speedup.
The estimator, dtype, cache policy and synchronization follow the real run.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback

import numpy as np
import pandas as pd
import torch

from benchmark_selective_scale import OFFICIAL, RESULTS, _measure, _resolve

# ---- Metadata only. (support, queries, columns, classes)
SHAPES = (
    (634460, 198270, 23, 2),
    (429571, 134241, 11, 4),
    (50667, 25334, 170, 2),
    (33334, 16667, 212, 2),
    (100000, 50000, 10, 2),
)
POINTS = (
    "dense/1/0", "t1_codes_first/1/0", "t1_codeskv_first/1/0",
    "a1_guided_codeslooboth_4096_first/1/f25", "a1_guided_codesloobothidx_4096_first/1/f25",
    "a1_guided_codeslooboth_4096_first/1/f50", "t1_codessample_first/1/f85",
)


def _table(
    shape: tuple[int, ...], seed: int, structured: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    n, q, d, c = shape
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n + q, d), dtype=np.float32)
    x[:, 0] = rng.integers(0, 64, n + q)
    x[::133, -1] = np.nan
    y = rng.integers(0, c, n)
    if structured:
        x[:, 1] = rng.integers(0, 2048, n + q)
        x[n::7, 0] = 70
        x[1:n:5] = x[:n - 1:5]
        if c > 2:
            y = rng.integers(0, c - 1, n)
            y[:5] = c - 1
    frame = pd.DataFrame(x)
    if structured:
        frame.columns = [f"x{j}" for j in range(d)]
        frame["x0"] = pd.Categorical(frame["x0"].astype(int).astype(str))
        frame["x1"] = frame["x1"].astype(int).astype(str)
    return frame.iloc[:n], y, frame.iloc[n:]


def _jobs(shards: int, points: list[str], shapes: list[int]) -> list[list[tuple]]:
    """Balance attention costs across GPUs before opening any results."""
    jobs = []
    for index in shapes:
        n, q, d, _ = SHAPES[index]
        for point in points:
            _, cfg = _resolve(argparse.Namespace(target=8192, seed=42, ckpt=OFFICIAL), point, n, "amp")
            k = cfg.k or n
            jobs.append((cfg.n_estimators * (k + q) * (k + 50 * d), index, point))
    buckets = [[] for _ in range(shards)]
    costs = [0] * shards
    for size, index, point in sorted(jobs, reverse=True):
        slot = costs.index(min(costs))
        buckets[slot].append((index, point))
        costs[slot] += size
    return buckets


# ---- Record failures as first-class observations
def main() -> None:
    """Measure one cold fit and one repeated prediction for each synthetic shape."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--points", nargs="+", default=POINTS)
    parser.add_argument("--shapes", type=int, nargs="+", choices=range(len(SHAPES)), default=range(len(SHAPES)))
    parser.add_argument("--structured", action="store_true", help="Test mixed types, ties and rare classes")
    parser.add_argument("--all_views", action="store_true", help="Verify one full query pass for each view")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or not args.name.replace("_", "").isalnum():
        parser.error("Invalid shard or run name")
    cfg = argparse.Namespace(target=8192, seed=42, ckpt=OFFICIAL)
    work = _jobs(args.shards, args.points, args.shapes)[args.shard]
    dst = RESULTS / args.name
    dst.mkdir(parents=True, exist_ok=True)
    errors = 0
    with (dst / f"stress_{args.shard:02d}.jsonl").open("x") as fp:
        for index, point in work:
            gc.collect()
            torch.cuda.empty_cache()
            n, q, d, c = shape = SHAPES[index]
            method, spec = _resolve(cfg, point, n, "amp")
            record = dict(shape=index, structured=args.structured, n=n, q=q, d=d, classes=c, point=point)
            print("BEGIN", record, flush=True)
            start = time.perf_counter()
            try:
                stats, prob, classes = _measure(spec, method, 17, *_table(shape, cfg.seed, args.structured))
                if (len(classes) != c or prob.shape != (q, c) or not np.allclose(prob.sum(1), 1, atol=2e-5)
                        or (prob < 0).any() or stats["repeat_diff"] > 2e-3):
                    raise ValueError("Invalid output, class count, or repeat consistency")
                record.update(stats)
                if args.all_views:
                    views = stats["actual_views"]
                    k = spec.k or n
                    if (views != spec.n_estimators or stats["contexts"] != views or stats["probes"]
                            or stats["support_slots"] != views * k):
                        raise ValueError("Wrong number of full-query contexts, support slots or probes")
                    record.update(support_updates=12 * k * views, query_updates=12 * q * views,
                                  single_view_pairs=views * k * (k + q) / (n * (n + q)))
                del prob
            except Exception as exc:
                errors += 1
                traceback.print_exc()
                record.update(error=f"{type(exc).__name__}: {exc}"[:500])
            record.update(total_s=time.perf_counter() - start)
            line = json.dumps(record, default=float)
            print(line, flush=True)
            print(line, file=fp, flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
