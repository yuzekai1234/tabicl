"""One-likelihood supplement to the frozen RARS classification evaluation.

    bash scripts/run_rars_compact.sh forest00 4 4 8 forest --wide
    bash scripts/run_rars_compact.sh forest01 0 8 32 forest
    bash scripts/run_rars_compact.sh extra00 0 8 8 score --watch 3600

Independent of the primary scoring queue. Tree observations on the thirteen
distinct training references (one shared full fit plus four per ordered draw)
are cached without test labels. Large multiclass jobs are assigned per fit.
No cache reuse is discounted in the per-prediction account.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import time
import traceback
import warnings
from pathlib import Path
from typing import Iterator

import torch
from torch import Tensor

from _rars_value_read import Work, measurements
from _rars_value_selection import select
from compare_selective_paper import SEEDS, _bounded, bench
from study_rars_value import BASE, fingerprint, load_split, manifest, phase

FOLDER = BASE / "compact"
CACHE = FOLDER / "trees"


# ---- Schedule by input geometry alone
def _costs(count: int) -> dict[int, tuple[int, bool]]:
    result = {}
    for idx in range(count):
        with (BASE / "original" / f"{idx}.json").open() as fp:
            item = json.load(fp)
        n, d, c = (item[k] for k in ("n", "d", "c"))
        result[idx] = (int(n * min(d, 96) * c), c > 10 or n * min(d, 96) * c >= 8_000_000)
    return result


def _runs(
    mode: str, size: dict, wide: bool, indices: list[int] | None,
) -> list[tuple[int, int]]:
    order = sorted(indices if indices else size, key=lambda i: -size[i][0])
    if mode == "score":
        return [(i, -1) for i in order if not wide or size[i][1]]
    groups = [(i, w) for w in range(13) for i in order if size[i][1]]
    if not wide:
        groups.extend((i, -1) for i in order if not size[i][1])
    return groups


def _cache(i: int, pos: int) -> Path:
    return CACHE / f"{i}_{pos}.pt"


def _fits(i: int, is_wide: bool) -> list[Path]:
    return [_cache(i, w) for w in (range(13) if is_wide else (-1,))]


def bank_inputs(x: Tensor, y: Tensor, q: Tensor, ids: Tensor, seed: int) -> tuple:
    """Return U and its disjoint internal fit/receiver positions, exactly as in the locked study."""
    mask = torch.ones(len(y), device=y.device, dtype=torch.bool)
    mask[ids] = False
    gen = torch.Generator(device=x.device).manual_seed(seed + 707)
    u = y[mask]
    folds = torch.randperm(len(u), generator=gen, device=x.device).tensor_split(3)
    return x[mask], u, torch.cat((x[ids], q)), folds


def _forest(
    x: Tensor, y: Tensor, q: Tensor, c: int, seed: int, key: str,
) -> dict:
    bill, costs = Work(), {}
    with phase(costs, "trees"):
        values = measurements(x, y, q, c, seed, "TX", bill)
    if not all(torch.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite tree observation")
    return dict(key=key, fit=len(x), dest=len(q), trees=asdict(bill), cost=costs["trees"],
                features=fingerprint(x, y, q), values={k: v.cpu() for k, v in values.items()})


def _calculate(meta: dict, x: Tensor, y: Tensor, q: Tensor, pos: int) -> dict:
    c = meta["c"]
    out = {}
    if pos in (-1, 0):
        out[0] = _forest(x, y, q, c, 42, meta["features"])
    for i, trial in enumerate(SEEDS):
        if pos != -1 and not 1 + 4*i <= pos < 5 + 4*i:
            continue
        seed = bench._seed(meta["dataset"], meta["split"], trial)
        ids = select(x, y, seed).ids
        key = fingerprint(ids)
        raw, u, dest, folds = bank_inputs(x, y, q, ids, seed)
        offset = 1 + 4*i
        if pos in (-1, offset):
            out[offset] = _forest(raw, u, dest, c, seed, key)
        for j, held in enumerate(folds):
            if pos not in (-1, offset + 1 + j):
                continue
            fit = torch.cat([s for k, s in enumerate(folds) if k != j])
            out[offset + 1 + j] = _forest(raw[fit], u[fit], raw[held], c, seed, key)
        print("draw", meta["idx"], trial, pos, flush=True)
    if set(out) != (set(range(13)) if pos == -1 else {pos}):
        raise ValueError("Incomplete tree cache")
    return dict(meta=meta, forest=out)


def read_forest(meta: dict, wide: bool) -> dict:
    """Join an exact set of thirteen independently charged fits."""
    bank = {}
    for file in _fits(meta["idx"], wide):
        piece = torch.load(file, weights_only=True, map_location="cpu")
        if piece["meta"] != meta or set(piece["forest"]) & set(bank):
            raise ValueError("Tree reference mismatch")
        bank.update(piece["forest"])
    if set(bank) != set(range(13)):
        raise ValueError("Missing reference")
    return bank


# ---- Atomic tickets across sessions
def tickets(
    args: argparse.Namespace, shape: dict, root: Path,
) -> Iterator[tuple[int, int, Path]]:
    folder = root / ("tickets" if args.indices is None else "retry_" + args.run)
    folder.mkdir(parents=True, exist_ok=True)
    backlog = _runs(args.mode, shape, args.wide, args.indices)
    stamp = time.time()
    while backlog:
        missing = []
        for idx, pos in backlog:
            dest = _cache(idx, pos) if args.mode == "forest" else root / f"{idx}.json"
            key = folder / f"{idx}_{pos}"
            if dest.exists() or key.exists():
                continue
            if args.mode == "score" and not all(f.is_file() for f in _fits(idx, shape[idx][1])):
                missing.append((idx, pos))
                continue
            try:
                with key.open("x") as fp:
                    fp.write(f"{args.run} {args.worker}\n")
            except FileExistsError:
                continue
            yield idx, pos, dest
            stamp = time.time()
        backlog = missing
        if not backlog or time.time() - stamp >= args.watch:
            break
        time.sleep(10)


@torch.no_grad()
def main() -> None:
    """Use an isolated queue and a fresh run folder. Never overwrite any earlier record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("worker", type=int)
    parser.add_argument("mode", choices=("forest", "score"))
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--watch", type=int, default=0)
    args = parser.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    jobs = manifest()
    shape = _costs(len(jobs))
    root = CACHE if args.mode == "forest" else FOLDER / "scores"
    run = FOLDER / "runs" / args.run
    with _bounded(), (run / f"part_{args.worker}.jsonl").open("x") as log:
        for idx, pos, dest in tickets(args, shape, root):
            start = time.time()
            print("begin", idx, pos, jobs[idx][0]["dataset"], start, flush=True)
            tmp = run / f".{idx}_{pos}.{args.worker}.partial"
            try:
                meta, views, labels, classes, truth = load_split(idx, *jobs[idx])
                table = views[0][0]
                if args.mode == "forest":
                    block = _calculate(meta, table.x.float(), labels, table.query.float(), pos)
                    torch.save(block, tmp)
                    del block
                else:
                    from _rars_compact_score import evaluate
                    rows = evaluate(meta, views, labels, classes, truth, read_forest(meta, shape[idx][1]))
                    tmp.write_text(json.dumps(dict(meta=meta, rows=rows), allow_nan=False))
                os.link(tmp, dest)
                tmp.unlink()
                message = dict(idx=idx, pos=pos, dataset=meta["dataset"])
                del table, views, labels
            except Exception as exc:
                traceback.print_exc()
                message = dict(idx=idx, pos=pos, error=str(exc))
            torch.cuda.empty_cache()
            message["seconds"] = time.time() - start
            print("done", message, flush=True)
            log.write(json.dumps(message) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
