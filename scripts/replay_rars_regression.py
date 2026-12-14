"""Replay the standalone RARS API with evaluation labels made unavailable.

    python scripts/replay_rars_regression.py --out paper_v2
    python scripts/replay_rars_regression.py --out paper_v2 --native

Run on A800 after the blind inventory. Replay trial 17 on the first
official split of the shortest, median-length, longest and widest tables
of each suite, deduplicated. Selection uses schema and sizes only.
With --native, run the public estimator on every query in the first split
of every dataset, for full context and trial 17 truncation in both protocols.
No data files are written or modified by the masking context.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

import numpy as np
import pandas as pd

import _rars_reg_data as data
from _rars_reg_data import (
    CHECKPOINT, CHECKSUM, SEEDS, TARGET, Table, Task, _arena_indices, file_hash, inputs, seed_for, tasks,
)
from _rars_reg_model import Frozen
from _rars_reg_review import check, verified
from _rars_reg_run import PROTOCOLS, SUITES, destination, experiment, fingerprint, read_result, requested
from compare_rars_regression import SOURCES, predict_rars
from report_rars_regression import _export
from tabicl import TabICLRegressor


# ---- Deny TALENT target requests and replace all scoring labels in the in-memory OpenML table
@contextmanager
def mask_outcomes(task: Task) -> Iterator[None]:
    """Expose training labels only, without creating new copies of source files on disk."""
    original_array = np.load
    original_frame = pd.read_parquet

    def load_array(path: str | Path, *args, **kwargs) -> np.ndarray:
        if Path(path).name in ("y_test.npy", "y_val.npy"):
            raise ValueError("Evaluation labels requested during prediction")
        return original_array(path, *args, **kwargs)

    def load_frame(path: str | Path, *args, **kwargs) -> pd.DataFrame:
        frame = original_frame(path, *args, **kwargs)
        if TARGET in frame:
            check(task.suite == "tabarena", "Unexpected parquet table")
            _, query = _arena_indices(task, len(frame))
            values = frame[TARGET].to_numpy(dtype=np.float64, copy=True)
            values[query] = np.nan
            frame[TARGET] = values
        return frame

    with patch.object(np, "load", load_array), patch.object(pd, "read_parquet", load_frame), \
            patch.object(data, "outcomes", side_effect=ValueError("Scoring unavailable")):
        yield


def _sentinels(tables: pd.DataFrame) -> list[Task]:
    jobs = []
    for suite in SUITES:
        group = tables[tables.suite == suite].sort_values(["n", "name"])
        positions = [0, len(group) // 2, -1]
        names = set(group.iloc[positions]["name"])
        names.add(group.sort_values(["d", "name"]).iloc[-1]["name"])
        first = [job for job in tasks(suite, 1) if job.split in ("r0f0", "test") and job.name in names]
        check(len(first) == len(names), "Incomplete sentinel set")
        jobs.extend(first)
    return jobs


# ---- Public estimator parity. No reference to query targets, including when measuring deviations.
def _native(table: Table, ids: np.ndarray, count: int) -> tuple[np.ndarray, int]:
    model = TabICLRegressor(model_path=CHECKPOINT, allow_auto_download=False, use_amp=False, use_fa3=False,
                            batch_size=1, n_estimators=count, device="cuda", n_jobs=3, kv_cache=False)
    model.fit(table.x.iloc[ids], table.y[ids])
    views = sum(map(len, model.ensemble_generator_.ensemble_configs_.values()))
    estimates = model.predict(table.query)
    return np.asarray(estimates, dtype=np.float64), views


def _difference(values: np.ndarray, expected: np.ndarray, y: np.ndarray) -> dict:
    """Compute a prediction discrepancy in units of the available training labels."""
    check(values.ndim == 1 and values.shape == expected.shape, "Different prediction shapes")
    absolute = np.abs(values - expected)
    unit = float(y.std()) or 1.
    check(np.isfinite(absolute).all(), "Nonfinite discrepancy")
    return dict(train_sd=unit, max_abs=absolute.max(), scaled_max=absolute.max() / unit,
                scaled_rms=np.mean(np.square(absolute / unit)) ** .5)


def _parity(folder: Path, checksums: pd.DataFrame) -> pd.DataFrame:
    check(file_hash(CHECKPOINT) == CHECKSUM, "Wrong reference checkpoint")
    records = []
    for suite in SUITES:
        for task in tasks(suite, 1):
            if task.split not in ("r0f0", "test"):
                continue
            with mask_outcomes(task):
                table, digest = inputs(task)
            for protocol in PROTOCOLS:
                for part, method in (("reference", "full"), (str(SEEDS[0]), "subset")):
                    key = (task.suite, task.name, task.split, protocol, part)
                    path = destination(folder, task, protocol, part)
                    check(file_hash(path) == checksums.at[key, "sha256"], "Changed prediction")
                    meta, pred = read_result(path)
                    check(meta["data_sha"] == digest, "Masked inputs differ")
                    with mask_outcomes(task):
                        p, count = _native(table, pred.ids, requested(task, protocol))
                    check(count == meta["views"], "Different native view count")
                    difference = _difference(p, pred.means[method], table.y[pred.ids])
                    row = dict(suite=task.suite, name=task.name, split=task.split, protocol=protocol, method=method,
                               trial=part, k=len(pred.ids), q=len(p), views=count, **difference)
                    print(row, flush=True)
                    records.append(row)
    check(len(records) == 113 * 2 * 2, "Incomplete reference replay")
    return pd.DataFrame(records)


# ---- Test the public one-pass prediction against a disjoint process's archived control run
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--inventory", default="blind")
    parser.add_argument("--report", help="Output directory, defaults to replay or native")
    parser.add_argument("--native", action="store_true", help="Compare archived baselines with TabICLRegressor")
    args = parser.parse_args()
    folder = experiment(args.out)
    inventory = folder / experiment(args.inventory).name
    target = folder / experiment(args.report or ("native" if args.native else "replay")).name
    check(not target.exists(), "Use a new replay report name")
    manifest, blind = verified(inventory, ("files",))
    check(manifest["check_only"] and manifest["splits"] == 490 and manifest["files"] == 3920, "Missing inventory")
    check(manifest["code"]["trials"] == fingerprint(SOURCES), "Wrong primary source revision")
    _, audit = verified(folder / "audit", ("by_table", "splits", "sources"))
    checksums = blind["files"].set_index(["suite", "name", "split", "protocol", "part"])
    details = dict(inventory=file_hash(inventory / "manifest.json"), verifier=file_hash(Path(__file__)))
    if args.native:
        _export(target, {"native": _parity(folder, checksums)}, details)
        return
    engine = Frozen()
    records = []
    for task in _sentinels(audit["by_table"]):
        trial = SEEDS[0]
        seed = seed_for(task.name, task.split, trial)
        with mask_outcomes(task):
            table, digest = inputs(task)
        for protocol in PROTOCOLS:
            key = (task.suite, task.name, task.split, protocol, str(trial))
            path = destination(folder, task, protocol, str(trial))
            check(file_hash(path) == checksums.at[key, "sha256"], "Changed prediction archive")
            meta, pred = read_result(path)
            check(meta["data_sha"] == digest, "Masked data changed the input")
            with mask_outcomes(task):
                estimate = predict_rars(table.x, table.y, table.query, seed=seed,
                                        n_estimators=requested(task, protocol), engine=engine)
            expected = pred.means["ours"]
            diff = np.abs(estimate - expected)
            unit = np.std(table.y) or 1.
            check(np.isfinite(diff).all() and np.max(diff) / unit < 1e-5, "Replay differs on the training scale")
            row = dict(suite=task.suite, name=task.name, split=task.split, protocol=protocol, trial=trial,
                       n=len(table.y), q=len(table.query), d=table.x.shape[1], views=meta["views"],
                       identical=np.array_equal(estimate, expected), max_abs=diff.max(), scaled_max=diff.max() / unit)
            print(row, flush=True)
            records.append(row)
    _export(target, {"replay": pd.DataFrame(records)}, details)


if __name__ == "__main__":
    main()
