"""Experiment extensions to the fixed-budget worker, with independent code hashes.

Used by study_selective_turn.py. All extensions must retain the one-view
worker, paired splits, row budgets and mandatory shape ledger.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
from pathlib import Path
import re
import sys
from types import ModuleType
from typing import Callable
from unittest.mock import patch

import study_selective_flops as baseline
from study_selective_flops import _bounded, _inventory, _worker, COLLECTIONS, queue, rules, study


# ---- Run the same grid and ledger with new support-only evidence or write rules
def launch(
    script: str,
    description: str,
    *,
    kinds: tuple[str, ...] = baseline.KINDS,
    writes: tuple[str, ...] = ("resolution", "variance"),
    modules: tuple[ModuleType, ...] = (),
    session: Callable = nullcontext,
) -> None:
    """Execute an explicitly requested extension to the readout comparison."""
    def manifest(args: argparse.Namespace, task: dict) -> dict:
        meta = original(args, task)
        for filename in (__file__, baseline.__file__, *[x.__file__ for x in modules]):
            path = Path(filename).resolve()
            meta["hashes"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return meta

    original = baseline._manifest
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--name", required=True)
    p.add_argument("--devices", type=int, choices=range(8), nargs="+")
    p.add_argument("--collection", choices=COLLECTIONS, default="development")
    p.add_argument("--names", nargs="+", default=[])
    p.add_argument("--execute", action="store_true")
    p.add_argument("--shard", type=int)
    p.add_argument("--profiles", nargs="+", type=int, choices=(2, 4, 8), default=[4])
    p.add_argument("--kinds", nargs="+", choices=kinds, default=["union"])
    p.add_argument("--rules", nargs="+", choices=writes, default=[writes[0]])
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.set_defaults(seed=42, catalog="a53_catalog", target=8192, ckpt=study.scale.OFFICIAL, tabarena_repeats=1,
                   train_cap=0, query_cap=0, original_delta=False, file=str(Path(script).resolve()))
    args = p.parse_args()
    if (not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or min(args.seeds) <= 0
            or any(len(set(x)) != len(x) for x in (args.kinds, args.rules, args.seeds, args.profiles, args.names))):
        p.error("Nonempty plan with unique arms, budgets and seeds required")
    jobs, cfg = _inventory(args)
    if args.shard is not None:
        if not 0 <= args.shard < len(jobs):
            p.error("Bad task index")
        with _bounded(), rules._session(), patch.object(baseline, "_manifest", manifest), session():
            _worker(args, jobs[args.shard], cfg)
        return
    if (not args.devices or len(set(args.devices)) != len(args.devices)
            or (study.native.LOGS / args.name).exists() or (study.scale.RESULTS / args.name).exists()):
        p.error("Use a fresh name and distinct devices")
    plan = []
    for i, task in enumerate(jobs):
        cmd = [sys.executable, "-u", args.file, "--name", args.name, "--collection", args.collection,
               "--kinds", *args.kinds, "--rules", *args.rules, "--profiles", *map(str, args.profiles),
               "--seeds", *map(str, args.seeds), "--shard", str(i)]
        if args.names:
            cmd += ["--names", *args.names]
        plan.append((i, args.name, i, cmd, task["suite"], task["dataset"]))
    args.stage = "flop_ledger"
    print(args.collection, len(plan), "tasks", args.devices, flush=True)
    if args.execute:
        raise SystemExit(queue._execute(args, plan))
