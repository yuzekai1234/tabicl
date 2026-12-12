"""Schedule native length and precision experiments on independent A800 devices.

Run from an activated deployment under tmux. For example:
    python scripts/queue_selective_scale.py --name a68 \
        --cases short/32768/2048/amp native/0/2048/amp short32/32768/2048/fp32 \
        --points dense/1/0 dense/4/0 t1_dense_inherit/1/0 t2_retain_value_soft_first/1/f90 \
        --timed --repeats 3

For FP32 cases the mixed-only column suffixes become fp32. Common points after
this substitution are executed once. Each output is a standalone scale grid.
Separate queues do not share devices. Each table and its timing controls stay
on one worker for the whole job, including warmup, fitting and measurements.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
import time

import pandas as pd


# ---- One work unit per device
ROOT = Path("/data/yzk/tabicl")
LOGS = ROOT / "logs/selective"
RESULTS = ROOT / "results/selective"
CHECKOUT = Path(__file__).resolve().parents[1]
RUNNER = CHECKOUT / "scripts/benchmark_selective_scale.py"


def _worker(device: int, queue: Queue) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONPATH=f"{CHECKOUT}/src:{CHECKOUT}")
    while True:
        try:
            _, name, shard, cmd = queue.get_nowait()
        except Empty:
            return
        start = time.monotonic()
        with (LOGS / name / f"{shard}.log").open("x") as fp:
            fp.write(json.dumps(dict(command=cmd, device=device)) + "\n")
            fp.flush()
            status = subprocess.run(cmd, env=env, cwd=CHECKOUT, stdout=fp, stderr=subprocess.STDOUT, check=False)
            fp.write(f"Worker status={status.returncode} elapsed={time.monotonic() - start:.2f}\n")
        (LOGS / name / f"{shard}.status").write_text(f"{status.returncode}\n")


def _points(points: list[str], mode: str) -> list[str]:
    if mode == "fp32":
        points = [re.sub(r"_(stem|summary|first|amp)/", "_fp32/", s) for s in points]
    return list(dict.fromkeys(points))


def _cases(args: argparse.Namespace) -> list[tuple]:
    """Use measured table shapes only to order jobs. Never use prediction scores."""
    costs = []
    tables = pd.read_csv(RESULTS / "a53_catalog/tables.csv")
    tables = tables[tables.suite == "longdev"]
    if len(tables) != 8:
        raise ValueError("Expected the eight long validation tables")
    names = set()
    for case in args.cases:
        tag, cap, q, mode = case.split("/")
        name = args.name + "_" + tag
        if (not re.fullmatch("[a-zA-Z0-9_-]+", name) or mode not in ("fp32", "mixed", "amp", "protected")
                or min(int(cap), int(q)) < 0 or name in names or (LOGS / name).exists() or (RESULTS / name).exists()):
            raise ValueError("Invalid or repeated operating condition")
        names.add(name)
        n = tables.support.clip(upper=int(cap) or float("inf"))
        # With eight tables and eight shards, _work assigns largest cost first.
        task_cost = tables.splits * (n / 8192) * (n / 8192 + tables.features / 24)
        for shard, work in enumerate(sorted(task_cost, reverse=True)):
            cmd = [
                sys.executable, "-u", str(RUNNER), "--name", name, "--suite", "longdev",
                "--train_cap", cap, "--query_cap", q, "--modes", mode, "--shards", "8", "--shard", str(shard),
                "--sample_seeds", *map(str, args.sample_seeds), "--repeats", str(args.repeats),
                "--points", *_points(args.points, mode),
            ]
            if args.timed:
                cmd.append("--timed")
            if getattr(args, "preloaded", False):
                cmd.append("--preloaded")
            costs.append((work * (2.5 if mode == "fp32" else 1.), name, shard, cmd))
    return sorted(costs, key=lambda t: -t[0])


# ---- Queue entry
def main() -> None:
    """Launch an interleaved queue and record errors separately for each case."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--cases", required=True, nargs="+")
    p.add_argument("--points", required=True, nargs="+")
    p.add_argument("--sample_seeds", type=int, nargs="+", default=[17])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timed", action="store_true")
    p.add_argument("--preloaded", action="store_true", help="Exclude loading and reuse weights for all timed fits")
    p.add_argument("--devices", type=int, nargs="+", choices=range(8), default=list(range(8)),
                   help="Only schedule tasks on these physical A800 indices")
    args = p.parse_args()
    if (not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or len(set(args.points)) != len(args.points)
            or args.repeats < 1 or len(set(args.sample_seeds)) != len(args.sample_seeds)
            or len(set(args.devices)) != len(args.devices) or args.preloaded and not args.timed):
        p.error("Invalid experiment name or duplicate grid")
    cases = _cases(args)
    root = LOGS / args.name
    root.mkdir(exist_ok=False)
    (root / "grid.json").write_text(json.dumps(dict(args=vars(args), tasks=cases), indent=2))
    queue = Queue()
    names = sorted({c[1] for c in cases})
    code = 1
    try:
        for name in names:
            (LOGS / name).mkdir(exist_ok=False)
        for case in cases:
            queue.put(case)
        with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
            workers = [pool.submit(_worker, i, queue) for i in args.devices]
            for worker in workers:
                worker.result()
        code = 0
        for name in names:
            results = [int((LOGS / name / f"{i}.status").read_text()) for i in range(8)]
            bad = int(any(results))
            (LOGS / name / "exit_code").write_text(f"{bad}\n")
            code |= bad
    finally:
        (root / "exit_code").write_text(f"{code}\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
