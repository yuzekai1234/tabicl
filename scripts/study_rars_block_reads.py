"""Collect delete-one-block measurements from U, without consulting test targets.

On A800, use the same internal panels as the authorized training-only probes.

    bash scripts/run_rars_unified.sh ubread0 4 4 1 study_rars_block_reads.py --kind both --pilot
    bash scripts/run_rars_unified.sh ubread1 4 4 1 study_rars_block_reads.py --kind class --draws 1 2 3
    bash scripts/run_rars_unified.sh ubread2 4 4 1 study_rars_block_reads.py --kind regression

The regression bundle also retains the held-out responses inside U. All
measurements, work ledgers and split identities stay private to the experiment.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import time
import traceback

import numpy as np
import torch
from torch import Tensor

from _rars_compact_score import VARIANTS, _groups, metric
from _rars_lab import RUNS, large_fit
from _rars_reg_data import Task, inputs
from _rars_reg_run import _claim, fingerprint
from _rars_reg_sources import evaluate_sources
from _rars_shells import cells
from _rars_value_read import Work, measurements
from compare_selective_paper import _bounded
from predict_rars_continuous import digest
from study_rars_compact import bank_inputs
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule, selection
from study_rars_value import phase


BANK = ROOT / "ublock_bank"
NAMES = tuple(f"{prefix}{j}" for prefix in ("bins", "repbin") for j in (1, 2, 3))
FILES = ("study_rars_block_reads.py", "study_rars_reg_bank.py", "_rars_reg_sources.py", "_rars_reg_kernels.py",
         "_rars_value_read.py", "_rars_compact_score.py", "_rars_shells.py", "study_rars_compact.py")


# ---- Require each omitted row to be in one and only one holdout
@lru_cache(maxsize=1)
def _code() -> str:
    return fingerprint(FILES)


def _partition(folds: tuple[Tensor, ...], n: int) -> list[tuple[Tensor, Tensor]]:
    if len(folds) != 3 or n < 6 or any(x.ndim != 1 or abs(len(x)-n/3) >= 1 for x in folds):
        raise ValueError("Need three nonempty, balanced omitted groups")
    order = torch.cat(folds)
    if order.dtype != torch.long or not torch.equal(order.sort().values, torch.arange(n, device=order.device)):
        raise ValueError("Overlapping or incomplete omitted groups")
    return [(torch.cat([s for j, s in enumerate(folds) if j != i]), recv) for i, recv in enumerate(folds)]


def _path(group: str | Task, index: int) -> Path:
    if isinstance(group, str):
        if group not in NAMES or index not in range(238):
            raise ValueError("Only internal classification inputs")
        return BANK / group / f"{index}.pt"
    if group.suite not in ("dev", "tune"):
        raise ValueError("Only internal regression inputs")
    return result_path(BANK, group, index)


def _validate(info: dict, rows: int, n: int, k: int, trial: int, key: str, ids: Tensor) -> None:
    if (not torch.equal(ids, info["ids"].to(ids.device)) or k != len(ids) or k != (n+3)//4
            or trial != info["trial"] or key != info["key"] or info["code"] != _code()):
        raise ValueError("Different protocol, seed, order or input")
    if (len(info["costs"]) != 3 or len(info["subsets"]) != 3 or len(info["sizes"]) != 3
            or sum(info["sizes"]) != n-k or len(set(info["subsets"])) != 3 or rows <= k):
        raise ValueError("Incomplete three-way evidence")
    for a in info["values"]:
        if a.shape[:2] != (3, rows) or not torch.isfinite(a).all():
            raise ValueError("Invalid or nonfinite receiver observations")


# ---- Discrete version. Reuse the exact membership, vocabulary and seed of the original U calibration.
def _features(
    x: Tensor, labels: Tensor, dest: Tensor, c: int, seed: int, collector: dict,
) -> list[Tensor]:
    work = Work()
    with phase(collector, "all"):
        base = measurements(x, labels, dest, c, seed, "GCEBRTX", work)
        base.update(metric(x, labels, dest, c, seed, ordered=True))
        base["H"] = cells(x, labels, dest, c)["H"]
        groups = _groups(base, *VARIANTS["forest"])
    collector["trees"] = asdict(work)
    if work.extra.fits != 1 or work.boost.fits != 1:
        raise ValueError("Missing one tree request")
    return groups


def _discrete(panel: str, index: int) -> dict:
    data = torch.load(RUNS / panel / f"{index}.pt", weights_only=True, map_location="cpu")
    meta = data["meta"]
    x, labels, q, ids = (data[k].cuda() for k in ("x", "labels", "query", "ids"))
    raw, u, dest, folds = bank_inputs(x.float(), labels, q.float(), ids, meta["seed"])
    source = ("population" if panel.startswith("bins") else "reppop")+panel[-1]
    old = torch.load(RUNS / source / f"{index}.pt", weights_only=True, map_location="cpu")
    if any(meta[k] != old[k] for k in ("key", "assigned")):
        raise ValueError("Different omitted population")
    tree = old["b"]["T"]
    del old, data
    costs, subsets, sizes, records, errors = [], [], [], [], []
    with large_fit(meta):
        for keep, hold in _partition(folds, len(u)):
            part = {}
            groups = _features(raw[keep], u[keep], torch.cat((raw[hold], dest)), meta["c"], meta["seed"], part)
            fit_count = len(hold)
            diff = (groups[-1][:fit_count].cpu()-tree[hold.cpu()]).abs().amax(dim=(0, 1))
            if not torch.isfinite(diff).all() or diff.max() > 5.e-6:
                raise ValueError(("Different held-out forest", panel, index, diff))
            errors.append(diff.tolist())
            records.append([group[fit_count:].cpu() for group in groups])
            sizes.append(fit_count)
            costs.append(part)
            subsets.append(digest(keep, hold))
            del groups
    result = dict(key=meta["key"], assigned=meta["assigned"], ids=ids.cpu(), trial=meta["trial"], code=_code(),
                  costs=costs, subsets=subsets, sizes=sizes, errors=errors, seed=meta["seed"],
                  values=[torch.stack(columns) for columns in zip(*records, strict=True)])
    _validate(result, len(dest), len(labels), len(ids), meta["trial"], meta["key"], ids)
    return result


# ---- Continuous version. Each recipient is outside the feature and label reference.
def _continuous(task: Task, trial: int) -> dict:
    table, key = inputs(task)
    ids, evidence, basis, _ = recover(table, key, task, trial, "cpu")
    other, seed = selection(table, task, trial)
    if not np.array_equal(ids, other):
        raise ValueError("Different support")
    outside = np.setdiff1d(np.arange(len(table.y)), ids)
    order = np.random.default_rng(seed+707).permutation(len(outside))
    folds = torch.from_numpy(order).tensor_split(3)
    calibration = basis.new_empty((len(outside), basis.size(1)))
    costs, subsets, sizes, records = [], [], [], []
    for keep, hold in _partition(folds, len(outside)):
        recipients = np.concatenate([outside[hold.numpy()], ids])
        source = outside[keep.numpy()]
        if len(np.intersect1d(source, recipients)) or len(source)+len(recipients) != len(table.y):
            raise ValueError("Receiver entered a fit")
        outputs, work = evaluate_sources(table, source, recipients, seed, "cuda")
        if list(outputs) != list(evidence.weights):
            raise ValueError("Different regression feature order")
        block = torch.stack(list(outputs.values()), 1).cpu()
        calibration[hold] = block[:len(hold)]
        records.append(block[len(hold):].clone())
        costs.append(work)
        subsets.append(digest(keep, hold))
        sizes.append(len(hold))
    if not torch.isfinite(calibration).all():
        raise ValueError("Invalid held-out U observations")
    result = dict(key=key, ids=torch.from_numpy(ids), trial=trial, code=_code(), seed=seed,
                  costs=costs, subsets=subsets, sizes=sizes, errors=[], calibration=calibration,
                  values=[torch.stack(records)], names=list(evidence.weights))
    _validate(result, len(basis), len(table.y), len(ids), trial, key, torch.from_numpy(ids))
    return result


def discrete(panel: str, index: int, meta: dict, ids: Tensor) -> dict:
    """Load three fields on [A,Q] with fixed and verified order."""
    info = torch.load(_path(panel, index), weights_only=True, map_location="cpu")
    _validate(info, meta["k"]+meta["q"], meta["n"], meta["k"], meta["trial"], meta["key"], ids)
    if info["assigned"] != meta["assigned"] or info["seed"] != meta["seed"] or len(info["values"]) != 5:
        raise ValueError("Discrete split changed")
    return info


def continuous(task: Task, trial: int, key: str, ids: np.ndarray, rows: int, n: int) -> dict:
    """Recover validation outputs on U and the three matched continuous response blocks."""
    info = torch.load(_path(task, trial), weights_only=True, map_location="cpu")
    _validate(info, rows, n, len(ids), trial, key, torch.from_numpy(ids))
    if info["calibration"].shape != (n-len(ids), 22) or info["values"][0].shape[-1] != 22:
        raise ValueError("Wrong source dimensions")
    return info


# ---- Multi-GPU workers claim one training problem at a time
@torch.no_grad()
def main() -> None:
    """Build only the requested training-only panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=("class", "regression", "both"))
    parser.add_argument("--draws", nargs="+", type=int, default=[1, 2, 3], choices=range(1, 7))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    classification = [(NAMES[t-1], j) for j in range(238) for t in args.draws]
    regression = schedule(["internal"])
    if args.pilot:
        classification = [(NAMES[args.draws[0]-1], i) for i in (237, 81, 0)]
        regression = [regression[-1], regression[10], regression[0]]
    jobs = (classification if args.kind != "regression" else [])+(regression if args.kind != "class" else [])
    failures = 0
    with _bounded():
        for group, i in (reversed(jobs) if args.reverse else jobs):
            path = _path(group, i)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                continue
            with _claim(path.with_suffix(".lock")) as owned:
                if not owned or path.exists():
                    continue
                start = time.monotonic()
                try:
                    value = _discrete(group, i) if isinstance(group, str) else _continuous(group, i)
                    atomic(value, path)
                    print(path.parent.name, path.name, value["sizes"], value["errors"],
                          round(time.monotonic()-start, 2), flush=True)
                    del value
                except Exception:
                    print("failed", path, flush=True)
                    traceback.print_exc()
                    failures += 1
                    if failures >= 2:
                        raise
                torch.cuda.empty_cache()
    if failures:
        raise RuntimeError("Review missing records")


if __name__ == "__main__":
    main()
