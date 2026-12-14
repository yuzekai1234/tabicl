"""Prepare frozen, blind regression evidence for the paired injection experiments.

Usage on A800: bash scripts/run_rars_unified.sh bank0 0 8 2 study_rars_reg_bank.py
No outcomes or official predictions are read. Base-source fits are shared across
counterfactuals, not across data splits. Costs are charged on every use.
"""

from __future__ import annotations

import argparse
import os
import time
import traceback
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import _rars_reg_reader as reader
from _rars_reg_data import SEEDS, Table, Task, inputs, seed_for, tasks
from _rars_reg_model import select_rows
from _rars_reg_run import _claim, fingerprint
from compare_rars_regression import SOURCES


ROOT = Path(__file__).resolve().parents[1] / "results" / "unified"
BANK = ROOT / "reg_bank"
SOURCE = "ac3f56f05658b2547f68134d9d4ae3d00664ff765a77d406dc79ebe9cf035479"
PANELS = {"internal": ("dev", "tune"), "check": ("check",), "formal": ("tabarena", "talent")}


# ---- The sole trial index used in all paired adversarial interventions
def schedule(panels: list[str], trials: tuple[int, ...] = SEEDS) -> list[tuple[Task, int]]:
    """Prefer large tasks in each panel. Obtain a full first trial before the others."""
    jobs = []
    for panel in panels:
        collection = [task for suite in PANELS[panel] for task in tasks(suite)]
        for trial in trials:
            jobs.extend((task, trial) for task in sorted(collection, key=lambda t: -t.size))
    return jobs


def result_path(folder: Path, task: Task, trial: int, suffix: str = ".pt") -> Path:
    """Address one file by immutable split and sampling trial."""
    return folder / task.suite / f"{task.key}-{trial}{suffix}"


def atomic(data: dict, path: Path) -> None:
    """Publish the tensor bundle only after full serialization."""
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def selection(table: Table, task: Task, trial: int) -> tuple[np.ndarray, int]:
    """Exactly match the earlier regression quarter protocol."""
    seed = seed_for(task.name, task.split, trial)
    return select_rows(table.y, (len(table.y) + 3) // 4, seed), seed


# ---- Record the out-of-fold basis without perturbing the baseline calculation
def _extract(table: Table, ids: np.ndarray, seed: int) -> dict:
    cache, coefficients = {}, []
    combine, weights = reader._combine, reader._weights

    def capture(values: torch.Tensor, labels: torch.Tensor, order: torch.Tensor) -> tuple:
        cache["basis"] = values
        return combine(values, labels, order)

    def record(values: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        result = weights(values, labels)
        coefficients.append(result)
        return result

    with patch.object(reader, "_combine", capture), patch.object(reader, "_weights", record):
        read = reader.evidence(table, ids, seed, compare_prior=True)
    assert len(coefficients) == 3
    basis = cache["basis"]
    for fold, w in zip((*read.order.tensor_split(2), slice(len(ids), None)), coefficients, strict=True):
        assert torch.equal(read.scores[fold], basis[fold] @ w)
    return dict(scores=read.scores.cpu(), order=read.order.cpu(), refit=torch.from_numpy(read.refit),
                disagreement=torch.from_numpy(read.disagreement), risk=read.risk, weights=read.weights,
                costs=read.costs, prior_disagreement=torch.from_numpy(read.prior_disagreement),
                basis=basis.cpu(), coefficients=torch.stack(coefficients).cpu())


def recover(
    table: Table,
    digest: str,
    task: Task,
    trial: int,
    device: str = "cuda",
) -> tuple[np.ndarray, reader.Evidence, torch.Tensor, torch.Tensor]:
    """Verify training input, order, trial, readout and source identity before reuse."""
    path = result_path(BANK, task, trial)
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    ids, seed = selection(table, task, trial)
    assert (digest, task.key, seed, SOURCE) == tuple(bundle[n] for n in ("digest", "key", "seed", "source"))
    assert np.array_equal(bundle["ids"].numpy(), ids)
    read = reader.Evidence(bundle["scores"].to(device), bundle["order"].to(device), bundle["refit"].numpy(),
                           bundle["disagreement"].numpy(), bundle["risk"], bundle["weights"], bundle["costs"],
                           bundle["prior_disagreement"].numpy())
    return ids, read, bundle["basis"].to(device), bundle["coefficients"].to(device)


def main() -> None:
    """Create blind caches under a process lock, retryable on interruption."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    p.add_argument("--trials", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    assert fingerprint(SOURCES) == SOURCE
    errors = count = 0
    for task, trial in schedule(args.panels, tuple(args.trials))[:args.limit]:
        path = result_path(BANK, task, trial)
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            continue
        with _claim(path.with_suffix(".lock")) as owned:
            if not owned or path.exists():
                continue
            start = time.time()
            try:
                table, digest = inputs(task)
                ids, seed = selection(table, task, trial)
                bundle = _extract(table, ids, seed)
                bundle.update(digest=digest, key=task.key, source=SOURCE, seed=seed, ids=torch.from_numpy(ids))
                atomic(bundle, path)
                count += 1
                print(task.suite, task.name, task.split, trial, len(ids), round(time.time() - start, 2), flush=True)
            except Exception:
                traceback.print_exc()
                errors += 1
                if errors >= 3:
                    break
    print("completed", count, "errors", errors)
    if errors:
        raise RuntimeError("See failures above")


if __name__ == "__main__":
    main()
