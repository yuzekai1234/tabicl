"""Expanded training-only calibration observations for the locked official follow-up on A800.

    bash scripts/run_rars_unified.sh upbo1 4 4 4 study_rars_paired_observations.py
    bash scripts/run_rars_unified.sh upbo2 4 4 3 study_rars_paired_observations.py --reverse

Individual fitting tasks are resumable. A held receiver is absent from every source.
No test data are passed to the observation function.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
import traceback
import warnings

import torch
from torch import Tensor

from _rars_reg_data import file_hash
from _rars_reg_run import _claim, fingerprint as code_hash
from _rars_value_selection import select
from compare_selective_paper import SEEDS, _bounded, bench
from study_rars_block_reads import FILES as WORK, _features
from study_rars_compact import _costs, bank_inputs
from study_rars_paired_refit import split
from study_rars_reg_bank import ROOT
from study_rars_union import ROOT as PRIMARY
from study_rars_value import BASE, fingerprint, load_split, manifest, receiver_order


# ---- Fix the exact development decision before touching the official measurements
OUT = BASE / "paired_observations"
SOURCES = (*WORK, "study_rars_paired_refit.py", "study_rars_paired_observations.py", "_rars_value_selection.py")
LOCK = "d31da61aacaad0fa7a51b5737d8be125ee0deaeb00e57b14c6dd2bf9eceec847"


def decision() -> str:
    """Verify the frozen secondary hypothesis against the actual development arrays."""
    path = ROOT / "uj_refit_weights" / "manifest.json"
    meta = json.loads(path.read_text())
    if (file_hash(path) != LOCK or meta["advance"] is not True or meta["receipts"] != 1428
            or meta["exact_checks"] != 15708 or not all(meta["decisions"].values())
            or len(meta["files"]) != 5 or any(file_hash(path.parent/k) != v for k, v in meta["files"].items())):
        raise ValueError("Missing or inconsistent development lock")
    return LOCK


def location(idx: int, draw: int, fold: int) -> Path:
    """Return a unique file name for one measured reference."""
    if idx not in range(1340) or draw not in range(len(SEEDS)) or fold not in range(3):
        raise ValueError("Unknown split or calibration fold")
    return OUT / f"{idx}_{draw}_{fold}.pt"


def _record(
    x: Tensor, labels: Tensor, ids: Tensor, meta: dict, identity: str, draw: int, j: int, piece: tuple, seed: int,
) -> dict:
    source, target, hold, pair = piece
    if len(source)+len(target) != len(x) or len(labels) != len(x):
        raise ValueError("Observed a nontraining receiver")
    work = {}
    values = _features(x[source], labels[source], x[target], meta["c"], seed, work)
    if (len(values) != 5 or any(v.shape[:2] != (len(target), meta["c"]) or not torch.isfinite(v).all()
                                for v in values)):
        raise ValueError("Invalid measurements")
    return dict(idx=meta["idx"], draw=draw, trial=SEEDS[draw], fold=j, seed=seed, assigned=fingerprint(ids),
                row_key=meta["row_key"], training=fingerprint(x, labels), source=fingerprint(source, target),
                subset=pair, positions=fingerprint(hold), values=[v.cpu() for v in values],
                terms=fingerprint(*values), work=work, code=identity, lock=LOCK, rows=len(target), refs=len(source))


def read(
    meta: dict, x: Tensor, labels: Tensor, ids: Tensor, seed: int, draw: int, identity: str,
) -> tuple[list[Tensor], list[dict]]:
    """Validate measured inputs and restore the original order of U."""
    _, other, _, folds = bank_inputs(x, labels, x[:0], ids, seed)
    values, records = [], []
    train, selected = fingerprint(x, labels), fingerprint(ids)
    for j, (source, target, hold, pair) in enumerate(split(ids, len(labels), folds)):
        path = location(meta["idx"], draw, j)
        obj = torch.load(path, map_location="cpu", weights_only=True)
        expected = dict(idx=meta["idx"], draw=draw, trial=SEEDS[draw], fold=j, seed=seed, assigned=selected,
                        row_key=meta["row_key"], training=train, source=fingerprint(source, target), subset=pair,
                        positions=fingerprint(hold), code=identity, lock=LOCK, rows=len(target), refs=len(source))
        batch = obj.pop("values")
        if (any(obj[key] != value for key, value in expected.items()) or fingerprint(*batch) != obj["terms"]
                or len(batch) != 5 or any(v.shape[:2] != (len(hold), meta["c"]) for v in batch)):
            raise ValueError(("Incoherent calibration measurements", path))
        if not values:
            values = [v.new_empty((len(other), *v.shape[1:])) for v in batch]
        for dest, value in zip(values, batch, strict=True):
            dest[hold.cpu()] = value
        records.append(dict(obj, file=file_hash(path)))
    if any(not torch.isfinite(v).all() for v in values):
        raise ValueError("Incomplete held predictions")
    return values, records


# ---- One split per ordinary worker, but parallelize the long tail per source
def queue(indices: list[int] | None = None) -> list[tuple[int, int]]:
    """Prioritize high-cardinality trees, using only problem size for scheduling."""
    shape = _costs(1340)
    keys = sorted(indices or range(1340), key=lambda j: -shape[j][0])
    return [(j, t) for t in range(9) for j in keys if shape[j][1]]+[(j, -1) for j in keys if not shape[j][1]]


def process(idx: int, position: int, task: tuple, identity: str) -> int:
    """Compute missing observations only. Any reference can be replayed independently."""
    pending = [divmod(pos, 3) for pos in (range(9) if position < 0 else [position])
               if not location(idx, *divmod(pos, 3)).exists()]
    if not pending:
        return 0
    with _claim(OUT / f"job_{idx}_{position}.lock") as owned:
        if not owned:
            return 0
        meta, views, y, _, _ = load_split(idx, *task)
        x = views[0][0].x.float()
        original = json.loads((PRIMARY / f"{idx}.json").read_text())
        if original["meta"] != meta or len(original["rows"]) != len(SEEDS):
            raise ValueError("Different official data")
        done, current = 0, None
        for i, j in pending:
            path = location(idx, i, j)
            if path.exists():
                continue
            if current != i:
                seed = bench._seed(meta["dataset"], meta["split"], SEEDS[i])
                ids = select(x, y, seed).ids
                old = original["rows"][i]
                if (len(ids) != (len(y)+3)//4 or fingerprint(ids) != old["assigned"] or seed != old["seed"]
                        or SEEDS[i] != old["trial"] or fingerprint(receiver_order(ids, seed)) != old["folds"]):
                    raise ValueError("Selection or seed changed")
                _, _, _, folds = bank_inputs(x, y, x[:0], ids, seed)
                pieces = split(ids, len(y), folds)
                current = i
            start = time.monotonic()
            result = _record(x, y, ids, meta, identity, i, j, pieces[j], seed)
            tmp = path.with_suffix(f".{os.getpid()}.partial")
            torch.save(result, tmp)
            os.link(tmp, path)
            tmp.unlink()
            print("saved", idx, meta["dataset"], i, j, result["rows"], round(time.monotonic()-start, 3), flush=True)
            done += 1
    return done


@torch.no_grad()
def main() -> None:
    """Run only the training-reference measurement phase of this supplement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    identity = code_hash(SOURCES)
    print("lock", decision(), "code", identity, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = manifest()
    tasks = queue(args.indices)
    errors, count = 0, 0
    with _bounded():
        for idx, pos in (reversed(tasks) if args.reverse else tasks):
            try:
                count += process(idx, pos, jobs[idx], identity)
            except Exception:
                traceback.print_exc()
                errors += 1
                if errors >= 2:
                    raise
            torch.cuda.empty_cache()
    print("completed", count, flush=True)
    if errors:
        raise RuntimeError("Inspect failed references")


if __name__ == "__main__":
    main()
