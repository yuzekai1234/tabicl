"""Profile stable tree induction on random inputs, before any classifier change.

    RUNNER=study_selective_fused_histogram GPUS=7 bash scripts/study_selective.sh a184_hist

One untimed GPU warm-up, first invocation and randomized repetitions per
shape. No reuse of trees or CUDA graphs. Include all within-table setup.
This isolates kernel cost. Only the real scale benchmark measures usability.
"""

from __future__ import annotations

import argparse
import json
import random
import time

import torch
from torch import Tensor

from _selective_fused_histogram import histogram_backend
from benchmark_selective_scale import RESULTS
from tabicl._model._anchor_distinct import LEAF_BUDGETS
from tabicl._model._anchor_graph import fit_graph

# ---- Chosen from the range of omitted banks in development
SHAPES = (
    (5000, 9, 2), (12000, 21, 2), (25000, 12, 3), (24500, 180, 10),
    (70000, 18, 3), (120000, 21, 2), (420000, 23, 2),
)


def _fit(x: Tensor, y: Tensor, classes: int, seed: int, budget: str, fast: bool) -> tuple:
    stages, depth, bins, sample, rate = LEAF_BUDGETS[budget]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    with histogram_backend(fast):
        fit = fit_graph(x, y, classes, seed, stages, depth, bins, 16, sample, 3., rate, stable=True)
    torch.cuda.synchronize()
    return fit, 1e3 * (time.perf_counter() - start), (torch.cuda.max_memory_allocated() - base) / 2**20


# ---- Stability, step-by-step comparisons, and timing
def main() -> None:
    """Export all attempts and compare each fit to a matched reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--budgets", nargs="+", choices=("low", "wide"), default=("wide",))
    args = parser.parse_args()
    if (not 0 <= args.shard < args.shards <= len(SHAPES) or args.repeats < 1
            or not args.name.replace("_", "").isalnum()):
        parser.error("Invalid output, shard or repeat count")
    folder = RESULTS / args.name
    folder.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    with (folder / f"hist_{args.shard:02d}.jsonl").open("x") as fp:
        for n, d, c in SHAPES[args.shard::args.shards]:
            g = torch.Generator(device="cuda").manual_seed(n)
            x = torch.randn((n, d), generator=g, device="cuda")
            y = torch.randint(c, (n,), generator=g, device="cuda")
            x[::5] = x[0].clone()
            for budget in args.budgets:
                identical = 0
                for rep in range(-1, args.repeats):
                    # Use several seeds to expose differences in split ties.
                    seed = 173 + max(rep, 0)
                    timing = {}
                    for fast in rng.sample([True, False], 2):
                        timing[fast] = _fit(x, y, c, seed, budget, fast)
                    ref, ref_ms, ref_mib = timing[False]
                    test, ms, mib = timing[True]
                    exact = all(torch.equal(a, b) for a, b in zip(ref.tensors(), test.tensors()))
                    identical += int(exact)
                    delta = (ref.retrieve(x[:4096]) - test.retrieve(x[:4096])).abs()
                    record = dict(
                        n=n, d=d, classes=c, budget=budget, rep=rep, seed=seed, equal=exact,
                        reference=ref_ms, accelerated=ms, ref_mib=ref_mib, mib=mib,
                        maximum=float(delta.max()), mean=float(delta.mean()),
                    )
                    print(json.dumps(record), file=fp, flush=True)
                    del test, ref, timing
                print(n, d, c, budget, "identical", identical, "of", args.repeats + 1, flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
