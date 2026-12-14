"""Recover all 22 full-refit predictions on the internal regression panels.

    bash scripts/run_rars_unified.sh urefit 4 4 1 study_rars_refit_cache.py

Requires the exact original per-split evidence archive. No validation targets
are loaded. Predictions are checked against the pre-existing pooled endpoints.
"""

from __future__ import annotations

import time
import traceback

import numpy as np
import torch
from torch import Tensor

from _rars_reg_data import Task, inputs
from _rars_reg_reader import Evidence
from _rars_reg_run import _claim, fingerprint
from _rars_reg_sources import evaluate_sources
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule, selection


FOLDER = ROOT / "urefit_bank"
FILES = ("study_rars_refit_cache.py", "_rars_reg_sources.py", "_rars_reg_kernels.py", "study_rars_reg_bank.py")


def _check(values: Tensor, read: Evidence, weights: Tensor) -> None:
    if values.shape != (len(read.refit), len(weights)) or not torch.isfinite(values).all():
        raise ValueError("Wrong full refit shape")
    forecast = values@weights
    spread = ((values-forecast[:, None]).square()@weights).sqrt()
    np.testing.assert_array_equal(forecast.cpu().numpy(), read.refit)
    np.testing.assert_array_equal(spread.cpu().numpy(), read.disagreement)


@torch.no_grad()
def _compute(task: Task, trial: int, code: str) -> dict:
    if task.suite not in {"dev", "tune"}:
        raise ValueError("Internal training splits only")
    table, key = inputs(task)
    ids, read, _, coeff = recover(table, key, task, trial)
    other, seed = selection(table, task, trial)
    if not np.array_equal(ids, other):
        raise ValueError("Changed support")
    sources, work = evaluate_sources(table, np.arange(len(table.y)), ids[:0], seed, "cuda")
    if list(sources) != list(read.weights):
        raise ValueError("Changed source order")
    vals = torch.stack(list(sources.values()), 1)
    _check(vals, read, coeff[-1])
    return dict(code=code, key=key, trial=trial, seed=seed, ids=torch.from_numpy(ids), work=work, values=vals.cpu(),
                names=list(sources))


def refit(task: Task, trial: int, key: str, ids: np.ndarray, read: Evidence, weights: Tensor) -> Tensor:
    """Validate both full-reader outputs again before any change to calibration."""
    path = result_path(FOLDER, task, trial)
    data = torch.load(path, weights_only=True, map_location="cpu")
    if (data["code"] != fingerprint(FILES) or data["key"] != key or data["trial"] != trial
            or not np.array_equal(data["ids"].numpy(), ids) or data["names"] != list(read.weights)):
        raise ValueError("Full refit trial mismatch")
    values = data["values"].to(weights.device)
    _check(values, read, weights)
    return values


# ---- One immutable cache per original training split and sampling trial
def main() -> None:
    """Rebuild the original source matrix independently on the A800."""
    torch.set_num_threads(2)
    code = fingerprint(FILES)
    failures = 0
    for task, trial in schedule(["internal"]):
        path = result_path(FOLDER, task, trial)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            continue
        with _claim(path.with_suffix(".lock")) as owned:
            if not owned or path.exists():
                continue
            start = time.monotonic()
            try:
                packed = _compute(task, trial, code)
                atomic(packed, path)
                print("done", task.suite, path.name, round(time.monotonic()-start, 2), flush=True)
            except Exception:
                print("failed", task.suite, path, flush=True)
                traceback.print_exc()
                failures += 1
                if failures >= 2:
                    raise
            torch.cuda.empty_cache()
    if failures:
        raise RuntimeError("Review full-refit receipts")


if __name__ == "__main__":
    main()
