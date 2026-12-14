"""Official RARS classification, frozen population likelihood and value writes.

    bash scripts/run_rars_value.sh batch00 0 4 24 main
    bash scripts/run_rars_value.sh read00 4 4 16 access
    bash scripts/run_rars_value.sh score00 0 8 8 predict

The first two passes cache evidence without test targets. Scoring can start on
completed splits before all other fits finish. Workers in independent sessions
claim splits atomically. To retry failed tickets only, supply --indices ID ...
under a fresh run name. Never overwrite a successful output.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import time
import traceback
import warnings
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch import Tensor

import compare_selective_paper as paper
from _rars_value_fit import calibrate
from _rars_value_read import Work, groups, held_out, measurements
from _rars_value_selection import select
from _selective_shallow_flops import ReaderMeter
from compare_selective_paper import _bounded, bench, scale
from study_rars_joint import ARENA, ROOT, TALENT, _views

BASE = ROOT / "results" / "value"
PATTERN = "GNCERBTX"


# ---- Independent evidence and cost ledger
def fingerprint(*xs: Tensor) -> str:
    """Bind results to contents, order, dtype and shape of the exact inputs."""
    h = hashlib.sha256()
    for v in xs:
        v = v.detach().cpu().contiguous()
        h.update(str((v.dtype, tuple(v.shape))).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


@contextmanager
def phase(dest: dict, name: str) -> Iterator[None]:
    """Trace real matrix contractions and expose higher order operations separately."""
    meter = ReaderMeter()
    with meter.phase("metric"):
        yield
    events = meter.report()
    row = events["total"]
    for label, shape, _, _, copies in events["shapes"].get("metric", []):
        if "eigh" in label:
            row["eig_est"] = row.get("eig_est", 0) + 10 * shape[-1]**3 * copies
    dest[name] = row


@contextmanager
def restricted(condition: bool) -> Iterator[None]:
    """Limit simultaneous high-memory sections on one physical GPU."""
    if not condition:
        yield
        return
    physical = os.environ["CUDA_VISIBLE_DEVICES"]
    with (BASE / f".dense_{physical}.lock").open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX)
        try:
            yield
        finally:
            torch.cuda.empty_cache()
            fcntl.flock(fp, fcntl.LOCK_UN)


def receiver_order(ids: Tensor, seed: int) -> Tensor:
    """Return disjoint active folds in reproducible order."""
    gen = torch.Generator(device=ids.device).manual_seed(seed + 143)
    return torch.randperm(len(ids), device=ids.device, generator=gen)


def packed(z: Tensor, m: Tensor) -> dict:
    """Save a finite immutable score/representation pair."""
    if not (torch.isfinite(z).all() and torch.isfinite(m).all()):
        raise ValueError("Nonfinite evidence")
    return dict(z=z.cpu(), m=m.cpu(), evidence=fingerprint(z, m))


def build(x: Tensor, y: Tensor, q: Tensor, meta: dict) -> list[dict]:
    """Use the unselected rows for A and two training populations for Q."""
    c, rows = meta["c"], []
    cold, common = Work(), {}
    with phase(common, "whole"):
        first = measurements(x, y, q, c, 42, PATTERN.replace("N", ""), cold)
    for trial in paper.SEEDS:
        seed = bench._seed(meta["dataset"], meta["split"], trial)
        choice = select(x, y, seed)
        ids = choice.ids
        other = torch.ones(len(y), dtype=torch.bool, device=x.device)
        other[ids] = False
        u, target = y[other], y[ids]
        order = receiver_order(ids, seed)
        costs, bill = dict(common, bins=dict(matmul=int(choice.matrix))), Work()
        with phase(costs, "metric"):
            n = {**first, **measurements(x, y, q, c, seed, "N", bill)}
        with phase(costs, "active"):
            a = measurements(x[other], u, torch.cat((x[ids], q)), c, seed, PATTERN, bill)
        with phase(costs, "omitted"):
            b = held_out(x[other], u, c, seed, PATTERN, bill)
        variants = {}
        with restricted(len(y) * c >= 1_000_000):
            for key, trees in (("both", "TX"), ("cat", "T")):
                with phase(costs, key):
                    designs = [groups(v, "GNCERB", trees) for v in (a, b, n)]
                    pair = calibrate(target, u, order, *designs)
                    read = pair.combine()
                variants[key] = packed(read.logits, read.parts)
                del read, pair, designs
        del a, b, n
        rows.append(dict(trial=trial, seed=seed, ids=ids.cpu(), initial=choice.initial.cpu(),
                         order=order.cpu(), assigned=fingerprint(ids), folds=fingerprint(order),
                         swaps=int(choice.swaps), change=float(choice.discrepancy_change),
                         costs=costs, cold=asdict(cold), trees=asdict(bill), **variants))
        print("draw", meta["dataset"], meta["split"], trial, time.time(), flush=True)
    return rows


# ---- Split manifest, test labels are handed only to the final scorer
def manifest() -> list[tuple[dict, int]]:
    """Schedule expensive work early, including long-tail multiclass tasks."""
    bench.BENCH = ARENA
    tasks = paper._tasks(None) + paper._tasks(TALENT)
    large = {"helena", "one-hundred-plants-shape", "internet_usage", "volkert", "walking-activity"}
    tasks.sort(key=lambda t: (t["dataset"] not in large, -t["size"]))
    jobs = [(t, j) for j in range(30) for t in tasks if t["suite"] == "tabarena" or j == 0]
    if len(jobs) != 1340 or len(tasks) != 238:
        raise ValueError("Unexpected benchmark inventory")
    return jobs


def load_split(idx: int, task: dict, j: int) -> tuple:
    """Use exactly the paper's official splits and frozen preprocessing."""
    suite, name = task["suite"], task["dataset"]
    bench.BENCH = ARENA if suite == "tabarena" else str(TALENT.parent.parent)
    cfg = argparse.Namespace(suite=suite, train_cap=0, query_cap=0, tabarena_repeats=10)
    split, x, y, q, truth, tr, te = next(itertools.islice(scale._tables(cfg, task), j, None))
    classes, index = np.unique(y, return_inverse=True)
    views = _views(x, y, q, classes)
    table = views[0][0]
    labels = torch.as_tensor(index, device="cuda", dtype=torch.long)
    meta = dict(idx=idx, suite=suite, dataset=name, split=split, n=len(y), q=len(q),
                d=int(x.shape[1]), c=len(classes), row_key=scale._key(suite, name, split, tr, te),
                features=fingerprint(table.x, labels, table.query))
    return meta, views, labels, classes, truth


def _ready(mode: str, idx: int) -> bool:
    parent = dict(predict="main", ratios="access")
    return mode not in parent or (BASE / parent[mode] / f"{idx}.pt").is_file()


def _dispatch(mode: str, idx: int, task: dict, j: int, dest: Path) -> dict:
    meta, views, labels, classes, truth = load_split(idx, task, j)
    table = views[0][0]
    if mode in ("main", "access"):
        method = build
        if mode == "access":
            from _rars_value_access import read_scopes
            method = read_scopes
        rows = method(table.x.float(), labels, table.query.float(), meta)
        torch.save(dict(meta=meta, rows=rows), dest)
    else:
        from _rars_value_predict import score
        parent = "main" if mode == "predict" else "access"
        evidence = torch.load(BASE / parent / f"{idx}.pt", weights_only=True, map_location="cpu")
        if evidence["meta"] != meta:
            raise ValueError("Changed split or preprocessing")
        rows = score(parent, views, labels, classes, truth, evidence)
        dest.write_text(json.dumps(dict(meta=meta, rows=rows), allow_nan=False))
    return meta


@torch.no_grad()
def main() -> None:
    """Claim each split once, retaining failed tickets and separate retry logs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("worker", type=int)
    parser.add_argument("mode", choices=("main", "access", "predict", "ratios"))
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--watch", type=int, default=0, help="Seconds to wait when caught up with evidence")
    args = parser.parse_args()
    torch.set_num_threads(2)
    warnings.filterwarnings("once")
    jobs = manifest()
    root = BASE / args.mode
    log = BASE / "runs" / args.run
    tickets = root / ("tickets" if args.indices is None else "retry_" + args.run)
    tickets.mkdir(parents=True, exist_ok=True)
    suffix = "pt" if args.mode in ("main", "access") else "json"
    pending = args.indices or list(range(len(jobs)))
    last = time.time()
    with _bounded(), (log / f"part_{args.worker}.jsonl").open("x") as fp:
        while pending:
            unseen = []
            for idx in pending:
                task, j = jobs[idx]
                dest = root / f"{idx}.{suffix}"
                ticket = tickets / str(idx)
                if dest.exists() or ticket.exists():
                    continue
                if not _ready(args.mode, idx):
                    unseen.append(idx)
                    continue
                try:
                    with ticket.open("x") as handle:
                        handle.write(f"{args.run} {args.worker}\n")
                except FileExistsError:
                    continue
                start = time.time()
                print("begin", idx, task["dataset"], j, start, flush=True)
                tmp = log / f".{idx}.{args.worker}.partial"
                try:
                    rec = _dispatch(args.mode, idx, task, j, tmp)
                    os.link(tmp, dest)
                    tmp.unlink()
                except Exception as exc:
                    traceback.print_exc()
                    rec = dict(idx=idx, dataset=task["dataset"], error=str(exc))
                torch.cuda.empty_cache()
                last = time.time()
                rec.update(seconds=last - start, gpu=os.environ["CUDA_VISIBLE_DEVICES"])
                fp.write(json.dumps(rec, allow_nan=False) + "\n")
                fp.flush()
                print("done", idx, rec.get("error", "ok"), round(last - start, 2), flush=True)
            pending = unseen
            if not pending or time.time() - last >= args.watch:
                break
            time.sleep(10)


if __name__ == "__main__":
    main()
