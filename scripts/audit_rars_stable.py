"""Recompute all supplemental scores twice with fixed vote and class reductions.

    python scripts/audit_rars_stable.py rerun 0 --watch 7200

Give each single-GPU worker its own integer worker number and a fresh run
name for its logs. Inputs are the archived tree measurements and the original
ordered rows. The originally scored comparison is never modified.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
import json
import os
from pathlib import Path
import time
import traceback
from typing import Iterator
from unittest.mock import patch
import warnings

import torch

import _rars_compact_score as study
from _rars_value_fixed import fixed_codes
from _rars_value_write import encoded
from audit_rars_coded import OUT, _differences, _metrics
from compare_selective_paper import _bounded
from study_rars_compact import FOLDER, _costs, read_forest
from study_rars_value import fingerprint, load_split, manifest

ROOT = OUT / "stable"
ATTRIBUTES = ("trial", "seed", "assigned", "folds", "k", "code", "neural", "raw_hash", "selection", "trees")


# ---- Two separate forward computations, each with one shared field per on/off pair
def _check(original: dict, current: dict, repeat: dict) -> dict:
    if any(original[k] != current[k] or current[k] != repeat[k] for k in ATTRIBUTES):
        raise RuntimeError("Changed tree support, code, row order or raw score")
    for key, stage in current["stages"].items():
        if stage.get("matmul", 0) != original["stages"][key].get("matmul", 0):
            raise ValueError(("Changed matrix cost", key))
    certificates = {}
    for arm, (pattern, _) in study.VARIANTS.items():
        cert = {}
        for key in ("field", "output", "groups", "direct_weight", "auxiliary_weight"):
            value = current[arm][key]
            if value != repeat[arm][key]:
                raise RuntimeError(("Non-repeatable calibration", arm, key))
            if ("NV" not in pattern or key not in ("field", "output")) and value != original[arm][key]:
                raise RuntimeError(("Changed invariant", arm, key))
            cert[key] = value
        for key, cost in current[arm]["write"].items():
            if cost["matmul"] != original[arm]["write"][key]["matmul"]:
                raise ValueError("Changed write cost")
        certificates[arm] = cert
    return certificates


def replay(idx: int, task: dict, j: int, wide: bool) -> dict:
    """Repeat all trials on one official split and quantify any numeric sensitivity."""
    meta, old, y, classes, truth = load_split(idx, task, j)
    source = json.loads((FOLDER / "scores" / f"{idx}.json").read_text())
    if source["meta"] != meta:
        raise RuntimeError("Unexpected sensitivity panel")
    views = encoded(old, y, len(classes))
    bank = read_forest(meta, wide)
    rows = []
    with fixed_codes(study) if meta["c"] > 10 else nullcontext():
        for position, draw in enumerate(source["rows"]):
            trial = draw["trial"]
            args = (position, trial, meta, views, y, bank)
            data, record = study.predict_all(*args)
            again, second = study.predict_all(*args)
            certs = _check(draw, record, second)
            if data.keys() != again.keys() or not all(torch.equal(data[k], again[k]) for k in data):
                raise RuntimeError(("Numerical reproducibility", idx, trial,
                                    [k for k in data if not torch.equal(data[k], again[k])]))
            del again, second
            archived = torch.load(FOLDER / "logits" / f"{idx}_{trial}.pt", weights_only=True, map_location="cpu")
            drift = {k: _differences(data[k], z) for k, z in archived.items()}
            checks = {k: fingerprint(data[k]) for k in archived}
            scores = _metrics(data, truth, classes)
            change = {k: {m: v - draw["metrics"][k][m] for m, v in item.items()} for k, item in scores.items()}
            rows.append(dict(**{k: record[k] for k in ATTRIBUTES}, official=scores, difference=change, hashes=checks,
                             certificates=certs, drift=drift, matched=len(data)))
            del data
    return dict(meta=meta, rows=rows)

# ---- Disjoint work queues
def _available(args: argparse.Namespace, shape: dict) -> Iterator[tuple[int, Path]]:
    keys = ROOT / ("tickets" if args.indices is None else "retry_" + args.run)
    keys.mkdir(parents=True, exist_ok=True)
    queue = sorted(args.indices or shape, key=lambda i: -shape[i][0])
    stamp = time.time()
    while queue:
        missing = []
        for idx in queue:
            file = ROOT / f"{idx}.json"
            ticket = keys / str(idx)
            if file.exists() or ticket.exists():
                continue
            if not (FOLDER / "scores" / file.name).is_file():
                missing.append(idx)
                continue
            try:
                with ticket.open("x") as fp:
                    fp.write(f"{args.run} {args.worker}\n")
            except FileExistsError:
                continue
            yield idx, file
            stamp = time.time()
        queue = missing
        if not queue or time.time() - stamp >= args.watch:
            return
        time.sleep(12)


@torch.no_grad()
def main() -> None:
    """Audit each available archive twice with deterministic reductions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("worker", type=int)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--watch", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    warnings.filterwarnings("once")
    jobs = manifest()
    shape = _costs(len(jobs))
    errors = 0
    with _bounded(), patch.object(study, "metric", partial(study.metric, ordered=True)):
        for i, file in _available(args, shape):
            start = time.time()
            print("begin", i, jobs[i][0]["dataset"], start, flush=True)
            try:
                result = replay(i, *jobs[i], wide=shape[i][1])
                temp = ROOT / f".{i}.{os.getpid()}.partial"
                temp.write_text(json.dumps(result, allow_nan=False))
                os.link(temp, file)
                temp.unlink()
                print("done", i, round(time.time()-start, 3), flush=True)
            except Exception:
                traceback.print_exc()
                errors += 1
            torch.cuda.empty_cache()
    if errors:
        raise ValueError(("Failures", errors))


if __name__ == "__main__":
    main()
