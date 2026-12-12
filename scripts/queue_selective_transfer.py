"""Schedule one paired native benchmark per device, in descending size order.

A800, conda tabicl; the default only validates a metadata plan. Use a fresh
name and add --execute under tmux to actually read tasks and evaluate them.

    python scripts/queue_selective_transfer.py --name dev_smoke --suites longdev \
        --cases long/16384/0 --devices 0 1 --timed --repeats 3 --points \
        dense/1/0 t1_codes_first/1/0 a1_sample_codeslooboth_4096_first/1/f25

Each worker records the scoped SDPA row-batch bound in addition to the
original model sources. The settings and output schema are unchanged.
Each {name}_{tag}_{suite} is a complete, untruncated benchmark_selective_scale
grid. Keep suites separate for latency matching; summarize equal grids together
to get both suite and conservative source-level estimates.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from queue import Queue
import re
import sys

import pandas as pd

from benchmark_selective_scale import OFFICIAL, _resolve, _work
from queue_selective_scale import LOGS, RESULTS, RUNNER, _worker


# ---- Metadata only
CATALOG = "a53_catalog"
SUITES = ("longdev", "tabarena", "talent")


def _bands(cases: list[str]) -> list[tuple[str, int, int]]:
    """Ensure support ranges are disjoint and independently identifiable."""
    bands = []
    for case in cases:
        key, low, high = case.split("/")
        lo, hi = int(low), int(high)
        if (not re.fullmatch("[a-zA-Z0-9]+", key) or lo < 1 or (hi and hi < lo)
                or any(tag == key or max(lo, l) <= min(hi or sys.maxsize, h or sys.maxsize)
                       for tag, l, h in bands)):
            raise ValueError(f"Invalid or overlapping support band: {case}")
        bands.append((key, lo, hi))
    return bands


def _cases(args: argparse.Namespace) -> list[tuple]:
    """Match the benchmark shard assignment exactly, without loading data."""
    if ("longdev" in args.suites and len(args.suites) != 1 or args.preloaded and not args.timed
            or not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or args.repeats < 1
            or any(not items or len(set(items)) != len(items)
                   for items in (args.devices, args.suites, args.points, args.cases, args.sample_seeds))):
        raise ValueError("Invalid or duplicate settings, or a mix of development and transfer suites")
    if (LOGS / args.name).exists() or (RESULTS / args.name).exists():
        raise FileExistsError(args.name)
    tasks = []
    for tag, low, high in _bands(args.cases):
        for suite in args.suites:
            name = f"{args.name}_{tag}_{suite}"
            if (LOGS / name).exists() or (RESULTS / name).exists():
                raise FileExistsError(name)
            cfg = argparse.Namespace(
                suite=suite, catalog=CATALOG, min_train=low, max_native=high, train_cap=0,
                datasets=None, shards=1, shard=0, ckpt=OFFICIAL, target=8192,
            )
            tables = _work(cfg)
            # With as many shards as tables and strictly positive proxy costs,
            # stable descending order (also used by _work) gives each one job.
            for shard, table in enumerate(tables):
                n = int(table["support"])
                for point in args.points:
                    _resolve(cfg, point, n, args.mode)
                cmd = [
                    sys.executable, "-u", str(RUNNER.with_name("study_selective_bound.py")), "--role", "scale",
                    "--name", name, "--suite", suite,
                    "--catalog", CATALOG, "--min_train", str(low), "--max_native", str(high),
                    "--train_cap", "0", "--query_cap", "0", "--tabarena_repeats", "1",
                    "--modes", args.mode, "--shards", str(len(tables)), "--shard", str(shard),
                    "--sample_seeds", *map(str, args.sample_seeds), "--repeats", str(args.repeats),
                    "--points", *args.points,
                ]
                if args.timed:
                    cmd.append("--timed")
                if args.preloaded:
                    cmd.append("--preloaded")
                work = table["splits"] * (n + table["query"]) * (n / 8192 + table["features"] / 24)
                tasks.append((work, name, shard, cmd, table["dataset"], n))
    if not tasks:
        raise ValueError("Empty assignment")
    return sorted(tasks, key=lambda t: -t[0])


# ---- Paired execution on a fixed set of devices
def _execute(args: argparse.Namespace, tasks: list[tuple]) -> int:
    root = LOGS / args.name
    root.mkdir(exist_ok=False)
    code = 1
    try:
        (root / "grid.json").write_text(json.dumps(dict(args=vars(args), tasks=tasks), indent=2))
        names = sorted({case[1] for case in tasks})
        for name in names:
            (LOGS / name).mkdir(exist_ok=False)
        queue = Queue()
        for task in tasks:
            queue.put(task[:4])
        with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
            threads = [pool.submit(_worker, i, queue) for i in args.devices]
            for worker in threads:
                worker.result()
        code = 0
        for name in names:
            folder = LOGS / name
            statuses = [int((folder / f"{i}.status").read_text()) for _, label, i, *_ in tasks if label == name]
            bad = int(any(statuses))
            (folder / "exit_code").write_text(f"{bad}\n")
            code |= bad
    finally:
        (root / "exit_code").write_text(f"{code}\n")
    return code


def main() -> None:
    """Print the plan first; use --execute to launch the complete grid."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--suites", nargs="+", choices=SUITES, required=True)
    p.add_argument("--cases", nargs="+", required=True, help="Tag/min_support/max_support, zero means no upper bound")
    p.add_argument("--points", nargs="+", required=True)
    p.add_argument("--mode", choices=("amp", "fp32"), default="amp")
    p.add_argument("--devices", type=int, choices=range(8), nargs="+", default=list(range(8)))
    p.add_argument("--sample_seeds", type=int, nargs="+", default=[17])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--timed", action="store_true")
    p.add_argument("--preloaded", action="store_true")
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    tasks = _cases(args)
    plan = pd.DataFrame([(t[1], t[-1]) for t in tasks], columns=["grid", "support"])
    print(plan.groupby("grid").support.agg(["size", "min", "max"]).to_string(), flush=True)
    if args.execute:
        raise SystemExit(_execute(args, tasks))


if __name__ == "__main__":
    main()
