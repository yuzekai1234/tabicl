"""Fixed deep support budgets with per-layer FLOPs and matched evidence.

    python scripts/study_selective_flops.py --name demo --collection development --devices 0 \
        --profiles 4 8 2 --seeds 17 --kinds base pair union --rules resolution variance --execute

Profiles are denominators: 4 means ceil(N/4). One view, the same queries
and no latency sweeps. Existing UCI experiments retain their original
interpretation. All new outcomes after opening those suites are exploratory.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import sys

import torch

import _selective_delivery as study
import _selective_flop_context as work
import _selective_neural_flops as neural
import _selective_shallow_flops as shallow
import measure_selective_extension as ext
import measure_selective_rules as rules
import queue_selective_interventions as queue
from study_selective_bound import _bounded


# ---- Use the exact frozen splits plus a second independent source flag
KINDS = ("base", "pair", "union", *work.relations.KINDS, *rules.KINDS)
COLLECTIONS = ("development", "long", "followup", "uci", "extension")
REPEATED = {"HTRU2", "DryBean"}


def _inventory(args: argparse.Namespace) -> tuple[list, argparse.Namespace]:
    new = args.collection == "extension"
    cfg = argparse.Namespace(**vars(args))
    if new:
        cfg.collection = "uci"
    jobs = (ext._tasks if new else ext.TASKS)(cfg)
    if args.names:
        jobs = [x for x in jobs if x["dataset"] in args.names]
        if set(args.names) != {x["dataset"] for x in jobs}:
            raise ValueError("Unknown table requested")
    return jobs, cfg


def _manifest(args: argparse.Namespace, task: dict) -> dict:
    meta = study._manifest(args, task)
    paths = [Path(item.__file__) for item in (work, neural, shallow, rules, ext, work.relations, rules.book)]
    if args.collection == "extension":
        paths.extend([ext.CATALOG, Path(ext.data.__file__)])
    for path in paths:
        meta["hashes"][str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    return meta


@torch.no_grad()
def _worker(args: argparse.Namespace, task: dict, cfg: argparse.Namespace) -> None:
    dest = study.scale.RESULTS / args.name
    dest.mkdir(exist_ok=True)
    log = dest / f"bill_{args.shard:03d}.jsonl"
    name, suite = task["dataset"], task["suite"]
    meta = _manifest(args, task)
    reader = ext._tables if args.collection == "extension" else ext.TABLES
    with log.open("x") as fp:
        for batch in reader(cfg, task):
            split, x, y, q, _, train, test = batch
            n = len(y)
            table = work.Table(batch)
            header = dict(suite=suite, dataset=name, split=split, row_key=study.scale._key(suite, name, split, train, test),
                          family=task["family"], strict_source=bool(task["strict_source"]) and name not in REPEATED,
                          n=n, q=len(q), d=x.shape[1], columns=table.x.size(1), c=table.c)
            arch = table.spec.metadata()
            if meta.setdefault("spec", arch) != arch:
                raise ValueError("Weights or architecture changed")
            teacher, result = work.full(table)
            fp.write(json.dumps(dict(**header, trial=0, divisor=1, **result), allow_nan=False) + "\n")
            fp.flush()
            print(suite, name, split, "full", flush=True)
            for trial in args.seeds:
                for divisor in args.profiles:
                    k = (n + divisor - 1) // divisor
                    seed = study.bench._seed(name, split, trial)
                    for result in work.draw(table, teacher, k, seed, args.kinds, args.rules):
                        row = dict(**header, trial=trial, divisor=divisor, **result)
                        fp.write(json.dumps(row, allow_nan=False) + "\n")
                        fp.flush()
                    print(suite, name, split, trial, divisor, flush=True)
            del table, teacher
            gc.collect()
    with log.with_suffix(".json").open("x") as fp:
        json.dump(meta, fp, indent=2, default=str)


# ---- One subprocess per dataset, no hidden retries or prediction ensembles
def main() -> None:
    """Emit a plan or execute an explicit operation."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--devices", type=int, choices=range(8), nargs="+")
    p.add_argument("--collection", choices=COLLECTIONS, default="development")
    p.add_argument("--names", nargs="+", default=[])
    p.add_argument("--execute", action="store_true")
    p.add_argument("--shard", type=int)
    p.add_argument("--profiles", nargs="+", type=int, choices=(2, 4, 8), default=[4])
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=["union"])
    p.add_argument("--rules", nargs="+", choices=["resolution", "variance"], default=["resolution"])
    p.add_argument("--seeds", type=int, nargs="+", default=[17])
    p.set_defaults(seed=42, catalog="a53_catalog", target=8192, ckpt=study.scale.OFFICIAL, tabarena_repeats=1,
                   train_cap=0, query_cap=0, original_delta=False, file=str(Path(__file__).resolve()))
    args = p.parse_args()
    if (not re.fullmatch("[a-zA-Z0-9_-]+", args.name) or min(args.seeds) <= 0
            or any(len(set(x)) != len(x) for x in (args.kinds, args.rules, args.seeds, args.profiles, args.names))):
        p.error("Nonempty plan with unique arms, budgets and seeds required")
    jobs, cfg = _inventory(args)
    if args.shard is not None:
        if not 0 <= args.shard < len(jobs):
            p.error("Bad task index")
        with _bounded(), rules._session():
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


if __name__ == "__main__":
    main()
