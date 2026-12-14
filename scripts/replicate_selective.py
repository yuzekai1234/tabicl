"""Re-evaluate paired methods across support and preprocessing seeds on longdev.

A800-80G-8, after conda activate tabicl in the deployment root:
    python scripts/replicate_selective.py --name a50_regions --views 4 --ks 8192 12288 \
        --sample_seeds 17 71 209 312 873 --methods full subset_cycle subset_cycle_nca \
        compact_region4_plain compact_region4_plain_uniform compact_region4_plain_nca \
        compact_region4_plain_hard compact_region4_plain_shift --check

One independent CSV/JSON shard per table and seed. Do not use these runs
as a latency benchmark: compact variants reuse logits and all methods reuse
preprocessing. Average over seeds within table, not as independent datasets.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
from queue import Queue
import re
import sys

from benchmark_selective_frontier import CHECKOUT, COST, LOGS, RESULTS, _worker


# ---- Per-table evaluation
SCRIPT = CHECKOUT / "scripts/eval_selective.py"


@dataclass(frozen=True)
class Repeat:
    """One matched set of ablations on the same table and support sample."""

    name: str
    shard: int
    seed: int
    trial: int
    methods: tuple[str, ...]
    ks: tuple[int, ...]

    @property
    def cost(self) -> float:
        """Run the wide tables first for balanced GPU utilization."""
        return COST["fp32"][self.shard]

    def command(self, args: argparse.Namespace) -> list[str]:
        """Set independent seeds for original ensemble views and the support partition."""
        cmd = [
            sys.executable, "-u", str(SCRIPT), "--name", self.name, "--suite", "longdev",
            "--shard", str(self.shard), "--shards", "8", "--seed", str(self.seed),
            "--sample_seed", str(self.trial), "--vary_view_seed", "--n_estimators", str(args.views),
            "--max_train", str(args.max_train), "--max_test", str(args.max_test),
            "--amp" if args.amp else "--no-amp",
            "--methods", *self.methods, "--ks", *map(str, self.ks),
        ]
        if args.check:
            cmd.append("--check")
        if args.ckpt is not None:
            cmd.extend(["--ckpt", str(args.ckpt)])
        return cmd

    def verify(self, repeats: int) -> None:
        """Check every requested operating point and any recorded hard support budgets."""
        path = RESULTS / self.name / f"longdev_{self.shard:02d}.csv"
        with path.open() as fp:
            rows = list(csv.DictReader(fp))
        expected = {(m, k) for m in self.methods for k in ((0,) if m == "full" else self.ks)}
        if (len(rows) != len(expected) or any(r["error"] for r in rows)
                or len({r["dataset"] for r in rows}) != 1
                or {(r["method"], int(r["k"])) for r in rows} != expected):
            raise ValueError(f"Incomplete job at {path}")
        for r in rows:
            if not all(math.isfinite(float(r[k])) for k in ("auc", "logloss", "acc")):
                raise ValueError(f"Invalid quality at {path}")
            if r.get("support_slots"):
                slots = int(float(r["support_slots"]))
                unique = int(float(r["unique_support"]))
                contexts = int(float(r.get("contexts") or r["views"]))
                if slots != int(r["k"]) * contexts or not int(r["k"]) <= unique <= min(slots, int(r["n_train"])):
                    raise ValueError(f"Unexpected number of deep states at {path}")


# ---- Queue and immutable logs
def main() -> None:
    """Schedule each seed combination on the same eight tasks."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--ks", type=int, nargs="+", default=[8192])
    p.add_argument("--sample_seeds", type=int, nargs="+", default=[17, 71, 209, 312, 873])
    p.add_argument("--view_seeds", type=int, nargs="+", default=[42])
    p.add_argument("--max_train", type=int, default=32768)
    p.add_argument("--max_test", type=int, default=2048)
    p.add_argument("--views", type=int, default=4)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    args.repeats = 1
    if (not re.fullmatch("[a-zA-Z0-9_-]+", args.name)
            or min(args.view_seeds + args.sample_seeds) < 0 or min(args.ks) < 1
            or min(args.max_train, args.max_test, args.views) < 1 or "full" not in args.methods
            or any(len(set(items)) != len(items) for items in (args.view_seeds, args.sample_seeds, args.methods, args.ks))
            or (args.ckpt is not None and not args.ckpt.is_file())):
        p.error("Invalid paired grid")
    jobs = [
        Repeat(f"{args.name}_v{v}_s{s}", i, v, s, tuple(args.methods), tuple(args.ks))
        for v, s, i in itertools.product(args.view_seeds, args.sample_seeds, range(8))
    ]
    if any((RESULTS / job.name).exists() for job in jobs):
        p.error("Each seed needs a new output directory")
    tasks = Queue()
    for job in sorted(jobs, key=lambda j: -j.cost):
        tasks.put(job)
    logdir = LOGS / args.name
    logdir.mkdir(exist_ok=False, parents=True)
    code = 1
    try:
        with (logdir / "grid.json").open("x") as fp:
            json.dump(vars(args), fp, default=str, indent=2)
        with ThreadPoolExecutor(max_workers=8) as pool:
            workers = [pool.submit(_worker, i, tasks, args) for i in range(8)]
            for worker in workers:
                worker.result()
        code = 0
    finally:
        with (logdir / "exit_code").open("x") as fp:
            fp.write(str(code) + "\n")


if __name__ == "__main__":
    main()
