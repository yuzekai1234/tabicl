"""Reproduce the classification draw in the frozen regression context on A800.

    export RARS_TALENT="$RARS_BENCH/talent/data"
    python scripts/run_rars_transfer.py --out transfer_replay

For the 20 older regression entries also marked as binary in the paper
release, this uses the training labels only. The scorer separately verifies
all 60 ordered index digests against BOTH existing classification arms.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from _rars_reg_data import CHECKSUM, SEEDS, TALENT, Task, file_hash, inputs, seed_for
from _rars_reg_model import Frozen
from _rars_reg_reader import evidence
from _rars_reg_review import check
from _rars_reg_run import _claim, destination, experiment, fingerprint, read_result, versions, write_result
from compare_rars_regression import SOURCES, _predict
from replay_rars_regression import mask_outcomes
from run_rars_catalog import INPUTS, PAPER_DATA, inventory, jobs
from tabicl._model._anchor_policy import AnchorPlan


# ---- The frozen classification selector only reads the labels in sample mode
SOURCES_TRANSFER = (*SOURCES, "run_rars_catalog.py", "run_rars_transfer.py")


def matched_tasks() -> list[Task]:
    """Retain the 20 same-name tasks with byte-identical training and query inputs."""
    frame = inventory()
    chosen = jobs(frame[frame.paper_task == "binclass"], False)
    check(len(chosen) == 20, "Expected 20 pairs")
    for task in chosen:
        for field in INPUTS:
            a = TALENT / task.name / field
            b = PAPER_DATA / task.name / field
            check(a.is_file() == b.is_file() and (not a.is_file() or file_hash(a) == file_hash(b)),
                  f"Unmatched source {task.name}/{field}")
    return chosen


def ordered_rows(y: np.ndarray, seed: int, device: str = "cuda") -> np.ndarray:
    """Use the historical AnchorPlan, including its probe reservation and class floor."""
    classes, code = np.unique(y, return_inverse=True)
    check(len(classes) == 2 and np.isfinite(y).all(), "Two finite target values required")
    labels = torch.as_tensor(code, dtype=torch.long, device=device)
    # Features are unused by the 'sample' rule. No classifier fitting is necessary.
    dummy = torch.zeros((len(y), 1), device=device)
    k = (len(y) + 3) // 4
    selected = AnchorPlan.build(dummy, labels, 2, k, seed, 4096, "sample", 2048).ids
    check(selected.numel() == selected.unique().numel() == k, "Invalid classification draw")
    return selected.cpu().numpy()


# ---- Only replace the draw. Keep the regression seed for all subsequent steps
def _one(task: Task, folder: Path, engine: Frozen, base: dict) -> None:
    with mask_outcomes(task):
        table, digest = inputs(task)
        n, q = len(table.y), len(table.query)
        for trial in SEEDS:
            seed = seed_for(task.name, task.split, trial)
            draw = seed_for(task.name, "0", trial)
            ids = ordered_rows(table.y, draw)
            path = destination(folder, task, "single", str(trial))
            info = dict(**base, task=asdict(task), n=n, q=q, d=table.x.shape[1], data_sha=digest, part=str(trial),
                        draw_seed=draw, seed=seed, protocol="single", requested=1)
            if path.exists():
                meta, pred = read_result(path)
                check(np.array_equal(pred.ids, ids) and all(meta[key] == value for key, value in info.items()),
                      "Mismatched transfer prediction")
                continue
            read = evidence(table, ids, seed, compare_prior=True)
            pred = _predict(engine, table, ids, read, 1, controls=True)
            pred.validate(n, q, 1)
            write_result(path, info, pred)
            print(task.name, trial, len(ids), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    args = parser.parse_args()
    root = experiment(args.out)
    check(0 <= args.worker < args.workers <= 4, "Invalid worker")
    check(not (root / "blind").exists() and not (root / "report").exists(), "Sealed output")
    tasks = matched_tasks()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    engine = Frozen()
    base = dict(checkpoint=CHECKSUM, code=fingerprint(SOURCES_TRANSFER), precision="fp32", environment=versions())
    for task in tasks[args.worker::args.workers]:
        folder = root / task.suite / task.key
        folder.mkdir(parents=True, exist_ok=True)
        with _claim(folder / ".transfer.lock") as acquired:
            if acquired:
                _one(task, root, engine, base)


if __name__ == "__main__":
    main()
