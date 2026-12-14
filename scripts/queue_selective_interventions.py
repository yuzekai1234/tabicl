"""Isolate each dataset in a new process, retaining all native folds and seeds.

    python scripts/queue_selective_interventions.py --name a244_trace --stage trace --devices 2 3 --execute
    python scripts/study_selective_native.py --name a244_trace --summary st244_trace
    python scripts/queue_selective_interventions.py --name a243_dev --stage cost --devices 0 --development

One GPU at a time per worker. No changes to the underlying experiment or
record format. The long-lived process never performs a GPU operation.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Queue
import re
import sys

from queue_selective_scale import LOGS, RESULTS, _worker
import study_selective_native as native


# ---- Worker startup arguments follow the registered grids
STAGES = ("trace", "channels", "boost", "full", "cost", "local")
HERE = Path(__file__).resolve().parent


def _worker_args(stage: str, suites: list[str]) -> list[str]:
    if stage not in STAGES:
        raise ValueError("Unknown stage")
    role = "native" if stage in ("trace", "local") else stage
    if stage == "cost":
        return [str(HERE / "profile_selective_transfer.py"), "--suites", *suites]
    if stage == "full":
        base = [str(HERE / "study_selective_dense_reader.py")]
    else:
        base = [str(HERE / "study_selective_bound.py"), "--role", role]
    if stage == "trace":
        flags = ["--profiles", "1/4", "1/2", "1/8", "--sample_seeds", "17", "71", "209", "312", "873",
                 "--original_delta"]
    else:
        flags = ["--profiles", "1/4", "--sample_seeds", "17", "71", "209"]
        if stage == "local":
            flags.extend(("--memory", "local"))
    return [*base, "--suites", *suites, "--reader", "paired", *flags]


def _plan(args: argparse.Namespace) -> list[tuple]:
    count = 8 if args.development else 47
    suites = ["longdev"] if args.development else ["tabarena", "talent"]
    cfg = argparse.Namespace(suites=suites, shards=count, catalog="a53_catalog", min_train=8193, max_native=0,
                             train_cap=0, datasets=None)
    tasks = native._tasks(cfg)
    if len(tasks) != count or any(len(t) != 1 for t in tasks):
        raise ValueError("Need exactly one complete native table per process")
    prefix = _worker_args(args.stage, suites)
    return [
        (index, args.name, index, [
            sys.executable, "-u", *prefix, "--name", args.name, "--shards", str(count), "--shard", str(index),
        ], task[0]["suite"], task[0]["dataset"])
        for index, task in enumerate(tasks)
    ]


def _execute(args: argparse.Namespace, plan: list[tuple]) -> int:
    root = LOGS / args.name
    root.mkdir(exist_ok=False)
    code = 1
    try:
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        (root / "grid.json").write_text(json.dumps(dict(args=settings, tasks=plan), indent=2))
        jobs = Queue()
        for item in plan:
            jobs.put(item[:4])
        with ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
            workers = [pool.submit(_worker, i, jobs) for i in args.devices]
            for worker in workers:
                worker.result()
        statuses = [int((root / f"{i}.status").read_text()) for i in range(len(plan))]
        code = int(any(statuses))
    finally:
        (root / "exit_code").write_text(f"{code}\n")
    return code


def main() -> None:
    """Check task membership first. Require a fresh name for the complete grid."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--development", action="store_true")
    p.add_argument("--devices", type=int, choices=range(8), nargs="+", required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if (not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or len(set(args.devices)) != len(args.devices)
            or (LOGS / args.name).exists() or (RESULTS / args.name).exists()):
        p.error("Provide a fresh experiment name and distinct devices")
    plan = _plan(args)
    print(args.stage, len(plan), "processes", args.devices, flush=True)
    if args.execute:
        raise SystemExit(_execute(args, plan))


if __name__ == "__main__":
    main()
