"""Interleave real A800 latency experiments without sharing a GPU.

Usage from the deployed project root (activate tabicl and run under tmux):
    python scripts/benchmark_selective_frontier.py --name a43_front --ks 4096 8192 \
        --modes fp32 mixed protected --ckpt /path/to/reader.ckpt

Each independent unit is one table, all methods and all repeated calls at a
fixed K and precision. Run the slowest units first on an eight-worker queue.
The same process, CUDA device and warm-up policy are used within each unit.
Pair ratios within a unit. Do not infer small cross-device time differences.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
import time


# ---- A800 project layout and early cost measurements
ROOT = Path("/data/yzk/tabicl")
LOGS = ROOT / "logs/selective"
RESULTS = ROOT / "results/selective"
SCRIPT = Path(__file__).with_name("benchmark_selective_real.py")
CHECKOUT = SCRIPT.absolute().parent.parent
# Measured seconds per longdev table in the a36_speed orchestration. These
# values affect only queue order, never a model, sample, precision or metric.
COST = {
    "fp32": (153, 135, 91, 102, 149, 113, 130, 448),
    "amp": (60, 47, 33, 44, 55, 39, 44, 226),
}
FLAGS = {
    "fp32": ["--no-amp"],
    "amp": ["--amp"],
    "mixed": ["--amp", "--fp32_columns"],
    "protected": ["--amp", "--fp32_columns", "--dense_fp32_columns"],
}
METHODS = ("dense", "reader", "compact", "kv", "reader_cache", "compact_cache")


@dataclass(frozen=True)
class Job:
    """All paired methods and repetitions for one table with one precision."""

    name: str
    mode: str
    k: int
    shard: int

    @property
    def cost(self) -> float:
        """Schedule long shapes first, avoiding idle time at the end."""
        return COST["fp32" if self.mode == "fp32" else "amp"][self.shard]

    def command(self, args: argparse.Namespace) -> list[str]:
        """Derive the common estimator and data protocol from a36_speed."""
        return [
            sys.executable, "-u", str(SCRIPT), "--name", self.name, "--suite", "longdev",
            "--ckpt", str(args.ckpt), "--k", str(self.k), "--sampling", "cycle", "--pool",
            "--pool_metric", args.pool_metric, "--sample_seed", str(args.sample_seed),
            "--repeats", str(args.repeats), "--warmup", "1", "--max_train", str(args.max_train),
            "--max_test", str(args.max_test), "--n_estimators", str(args.views),
            "--shard", str(self.shard), "--shards", "8", *FLAGS[self.mode], "--methods", *METHODS,
        ]

    def verify(self, repeats: int) -> None:
        """Fail on missing, repeated, nonfinite or failed observations."""
        path = RESULTS / self.name / f"real_{self.shard:02d}.csv"
        with path.open() as fp:
            rows = list(csv.DictReader(fp))
        expected = set(itertools.product(METHODS, range(repeats)))
        if (len(rows) != len(expected) or any(r["error"] for r in rows)
                or len({r["dataset"] for r in rows}) != 1
                or {(r["method"], int(r["rep"])) for r in rows} != expected):
            raise ValueError(f"Incomplete benchmark at {path}")
        for row in rows:
            if not all(math.isfinite(float(row[key])) for key in ("auc", "logloss", "cold_ms", "repeat_ms")):
                raise ValueError(f"Nonfinite measurement at {path}")


# ---- Independent workers
def _worker(gpu: int, tasks: Queue, args: argparse.Namespace) -> None:
    # A pre-existing tmux server may retain the editable installation from a
    # different checkout. Pin workers to the same sources as this driver.
    pythonpath = os.pathsep.join([str(CHECKOUT / "src"), str(CHECKOUT), os.environ.get("PYTHONPATH", "")])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONHASHSEED="0", OMP_NUM_THREADS="4",
               MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONPATH=pythonpath)
    while True:
        try:
            job = tasks.get_nowait()
        except Empty:
            return
        log = LOGS / args.name / f"{job.name}_{job.shard:02d}.log"
        cmd = job.command(args)
        print("Starting", gpu, job, flush=True)
        start = time.monotonic()
        with log.open("x") as fp:
            fp.write(json.dumps(dict(gpu=gpu, command=cmd)) + "\n")
            fp.flush()
            subprocess.run(cmd, cwd=CHECKOUT, stdout=fp, stderr=subprocess.STDOUT, env=env, check=True)
        job.verify(args.repeats)
        print("Finished", gpu, job, round(time.monotonic() - start, 1), flush=True)


def main() -> None:
    """Validate the entire grid before launching any measurement."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--ks", nargs="+", type=int, default=[4096, 8192])
    p.add_argument("--modes", choices=FLAGS, nargs="+", default=["fp32", "mixed", "protected"])
    p.add_argument("--pool_metric", choices=["angular", "l2", "nca"], default="nca")
    p.add_argument("--sample_seed", type=int, default=17)
    p.add_argument("--max_train", type=int, default=32768)
    p.add_argument("--max_test", type=int, default=2048)
    p.add_argument("--views", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if (not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name) or not args.ckpt.is_file()
            or min(*args.ks, args.views, args.repeats, args.max_test, args.max_train) < 1
            or max(args.ks) >= args.max_train or len(set(args.modes)) != len(args.modes)
            or len(set(args.ks)) != len(args.ks)):
        p.error("Invalid benchmark grid")
    jobs = [Job(f"{args.name}_{m}_{k}", m, k, i) for m, k, i in itertools.product(args.modes, args.ks, range(8))]
    if any((RESULTS / job.name).exists() for job in jobs):
        p.error("Choose a fresh run name")
    if not (CHECKOUT / "src/tabicl/_model/_selective.py").is_file():
        p.error("Run from the checkout containing the selective model")
    logs = LOGS / args.name
    logs.mkdir(parents=True, exist_ok=False)
    code = 1
    try:
        with (logs / "grid.json").open("x") as fp:
            json.dump(dict(args=vars(args), sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest()),
                      fp, default=str, indent=2)
        tasks = Queue()
        for job in sorted(jobs, key=lambda j: -j.cost):
            tasks.put(job)
        with ThreadPoolExecutor(max_workers=8) as pool:
            workers = [pool.submit(_worker, gpu, tasks, args) for gpu in range(8)]
            for worker in workers:
                worker.result()
        code = 0
    finally:
        with (logs / "exit_code").open("x") as fp:
            fp.write(str(code) + "\n")


if __name__ == "__main__":
    main()
