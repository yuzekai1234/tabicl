"""Run the joint regression protocol on A800 without reading test outcomes.

    bash scripts/run_rars_unified.sh urcheck01 4 4 1 study_rars_reg_union.py --panels check
    bash scripts/run_rars_unified.sh urpaper01 4 4 2 study_rars_reg_union.py --protocols paper
    bash scripts/run_rars_unified.sh ursingle01 4 4 1 study_rars_reg_union.py --protocols single

Reuse the authenticated, target-blind observation bank, billing a cold run on
every split. Only compare with prior outputs after all predictions are made.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from _rars_reg_data import CHECKSUM, SEEDS, Task, inputs, seed_for
from _rars_reg_model import Frozen
from _rars_reg_run import (
    PROTOCOLS, Prediction, _claim, destination, fingerprint, read_result, requested, versions, write_result,
)
from compare_rars_regression import SOURCES
from predict_rars_continuous import ARMS, digest, infer
from study_rars_reg_bank import ROOT, SOURCE, recover, schedule
from study_rars_reg_routes import ARCHIVE

FOLDER = ROOT / "reg_union"
FILES = SOURCES + (
    "predict_rars_continuous.py", "study_rars_reg_union.py", "_rars_rei_recipe.py",
    "_rars_kernel_rei.py", "_rars_links.py", "_rars_frame_write.py", "_rars_unified.py",
    "study_rars_reg_bank.py", "study_rars_reg_routes.py",
)
MATCH = {"subset": "subset", "prior": "prior", "reader": "reader", "previous": "ours",
         "previous_late": "late_only", "previous_write": "write_only", "previous_matched": "matched"}


def history(task: Task, protocol: str, part: str) -> Path:
    """Read-only reference directories, never used to construct a prediction."""
    name = "check_v2" if task.suite == "check" else "paper_v2"
    return destination(ARCHIVE / name, task, protocol, part)


def compare(
    task: Task, protocol: str, trial: int, key: str, baseline: Prediction,
) -> None:
    """Match even the original control variants before publishing the new record."""
    meta, old = read_result(history(task, protocol, str(trial)))
    if meta["data_sha"] != key or meta["checkpoint"] != CHECKSUM:
        raise ValueError("Changed input or weights")
    if not np.array_equal(baseline.ids, old.ids) or baseline.features != old.features:
        raise ValueError("Changed support or view count")
    for name, ref in MATCH.items():
        if not np.array_equal(baseline.means[name], old.means[ref]):
            raise ValueError(("Older prediction not reproduced", task.key, name, protocol))
        if baseline.bills[name] != old.bills[ref]:
            raise ValueError(("Older cost not reproduced", name, baseline.bills[name], old.bills[ref]))


def evaluate(
    engine: Frozen, task: Task, trial: int, protocol: str, identity: str, environment: dict, path: Path,
) -> None:
    """Check immutable inputs and use only training labels and query features."""
    table, key = inputs(task)
    ids, read, _, _ = recover(table, key, task, trial)
    count = requested(task, protocol)
    pred = infer(engine, table, ids, read, count, paired=True)
    compare(task, protocol, trial, key, pred)
    if set(pred.means) != set(ARMS):
        raise ValueError("Missing arm")
    info = dict(n=len(table.y), q=len(table.query), d=table.x.shape[1], task=asdict(task), requested=count,
                data_sha=key, part=str(trial), protocol=protocol, checkpoint=CHECKSUM, precision="fp32",
                code_sha=identity, bank_sha=SOURCE, seed=seed_for(task.name, task.split, trial), versions=environment,
                scores_sha={name: digest(x) for name, x in pred.means.items()})
    write_result(path, info, pred)


def main() -> None:
    """Run complete or resumed predeclared panels under a per-file advisory lock."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", nargs="+", choices=("check", "formal"), default=["formal"])
    p.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=["paper", "single"])
    p.add_argument("--trials", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    if fingerprint(SOURCES) != SOURCE:
        raise RuntimeError("Source drift in prior reader")
    identity, environment = fingerprint(FILES), versions()
    engine = Frozen()
    errors = completed = 0
    for task, trial in schedule(args.panels, tuple(args.trials))[:args.limit]:
        for protocol in args.protocols:
            path = destination(FOLDER, task, protocol, str(trial))
            path.parent.mkdir(exist_ok=True, parents=True)
            if path.exists():
                continue
            with _claim(path.with_suffix(".lock")) as owned:
                if not owned or path.exists():
                    continue
                start = time.monotonic()
                try:
                    print("begin", protocol, task.suite, task.key, trial, flush=True)
                    evaluate(engine, task, trial, protocol, identity, environment, path)
                    completed += 1
                    print("done", protocol, task.suite, task.key, trial, round(time.monotonic()-start, 3), flush=True)
                except Exception:
                    traceback.print_exc()
                    errors += 1
                    if errors >= 2:
                        raise
    print("completed", completed, "errors", errors)
    if errors:
        raise RuntimeError("Review failed jobs")


if __name__ == "__main__":
    main()
