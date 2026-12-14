"""Extend the frozen RARS study to the local, older TALENT catalogue on A800.

    export RARS_TALENT="$RARS_BENCH/talent/data"
    python scripts/run_rars_catalog.py --out catalog_replay --workers 4 --worker 0

Run one worker per GPU. Only predict the 29 extra entries. The separate
report checks the common inputs and reuses the locked predictions for the
other 90. No test or validation labels are consumed in this script.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

import catboost
import pandas as pd
import torch

from _rars_reg_data import BENCH, CHECKSUM, SEEDS, TALENT, Task, file_hash, inputs
from _rars_reg_model import Frozen
from _rars_reg_review import check
from _rars_reg_run import (
    PROTOCOLS, _claim, destination, experiment, fingerprint, read_result, requested, versions, write_result,
)
from compare_rars_regression import GAIN, RISK_SCALE, SOURCES, quarter
from replay_rars_regression import mask_outcomes
from run_rars_reference import reference


# ---- The two TALENT releases have different task types and table lists
PAPER_DATA = Path(os.environ.get("RARS_PAPER_DATA", Path(__file__).resolve().parents[1] / "data/talent/data"))
INDEX = BENCH / "talent_index.csv"
FILTERED = BENCH / "splits/talent_reg.csv"
INDEX_SHA = "ba3dc6b17c9af8729fad1ce0ce02c73c3542ffdf9c0a0d273e166cce04988ca0"
FILTERED_SHA = "ac151d7617386f6314f4e6452fa946b0fffac0e40c45a6a01d6046ad5f18ff9a"
INPUTS = ("N_train.npy", "C_train.npy", "y_train.npy", "N_test.npy", "C_test.npy")
PARTS = ("reference", *map(str, SEEDS))


def _metadata(folder: Path) -> dict[str, dict]:
    records = {p.parent.name: json.loads(p.read_text()) for p in sorted(folder.glob("*/info.json"))}
    check(len(records) == 300, f"Expected 300 datasets in {folder}")
    return records


def _regressions(info: dict[str, dict]) -> set[str]:
    return {name for name, meta in info.items() if meta["task_type"] == "regression"}


def inventory() -> pd.DataFrame:
    """List every regression task across both releases, including binary recodings."""
    check(file_hash(INDEX) == INDEX_SHA and file_hash(FILTERED) == FILTERED_SHA, "Different local benchmark index")
    paper, prior = _metadata(PAPER_DATA), _metadata(TALENT)
    new, old = _regressions(paper), _regressions(prior)
    index, filtered = pd.read_csv(INDEX), pd.read_csv(FILTERED)
    check((len(new), len(old), len(new & old)) == (100, 119, 90), "Wrong TALENT archives")
    check(len(index) == index.folder.nunique() == 300 and set(index[index.task_type == "regression"].folder) == old,
          "Incompatible benchmark index")
    subset = set(filtered.folder)
    check(len(filtered) == len(subset) == 106 and subset < old and len(subset & new) == 78, "Wrong local split")
    rows = []
    for name in sorted(new | old):
        data = prior[name] if name in old else paper[name]
        rows.append(dict(dataset=name, paper=name in new, catalog=name in old, filtered=name in subset,
                         paper_task=paper.get(name, {}).get("task_type", "absent"),
                         catalog_task=prior.get(name, {}).get("task_type", "absent"),
                         n=data["train_size"], q=data["test_size"],
                         d=data["n_num_features"] + data["n_cat_features"]))
    frame = pd.DataFrame(rows)
    check(len(frame) == 129 and not frame.dataset.duplicated().any(), "Incomplete union")
    return frame


def jobs(registry: pd.DataFrame, common: bool) -> list[Task]:
    """Order the requested part of the older catalogue with large contexts first."""
    selected = registry.loc[registry.catalog & (registry.paper == common)]
    tasks = [Task("talent", r.dataset, "test", int(r.n)) for r in selected.itertuples()]
    return sorted(tasks, key=lambda t: (-t.size, t.name))


def _base() -> dict:
    return dict(backbone=fingerprint(()), checkpoint=CHECKSUM, environment=versions(), precision="fp32",
                catalog_driver=file_hash(Path(__file__)), catalog_index=INDEX_SHA)


# ---- Schedule the extra rows without altering the locked 100-table loader
def _predict_one(engine: Frozen, root: Path, task: Task, base: dict) -> None:
    with mask_outcomes(task):
        table, digest = inputs(task)
        n, q = len(table.y), len(table.query)
        common = dict(**base, task=asdict(task), data_sha=digest, n=n, q=q, d=table.x.shape[1])
        for part in PARTS:
            if part == "reference":
                fn = reference
                spec = dict(code=fingerprint(("run_rars_reference.py",)), config=dict(neighbors=32))
            else:
                fn = quarter
                spec = dict(code=fingerprint(SOURCES), config=dict(
                    gain=GAIN, risk_scale=RISK_SCALE, denominator=4, selection="strata", catboost=catboost.__version__,
                ))
            info = dict(**common, **spec, part=part)
            pending = []
            for protocol in PROTOCOLS:
                path = destination(root, task, protocol, part)
                if path.exists():
                    saved, _ = read_result(path)
                    check(saved["protocol"] == protocol and all(saved[k] == v for k, v in info.items()),
                          f"Cannot reuse different prediction {path}")
                else:
                    pending.append(protocol)
            if not pending:
                continue
            completed = []
            for protocol, pred in fn(engine, table, task, part, pending):
                check(protocol in pending and protocol not in completed, "Unexpected view protocol")
                count = requested(task, protocol)
                pred.validate(n, q, count)
                header = dict(**info, protocol=protocol, requested=count)
                write_result(destination(root, task, protocol, part), header, pred)
                completed.append(protocol)
                print(task.name, part, protocol, n, q, len(pred.ids), len(pred.features), flush=True)
            check(completed == pending, "Missing protocol")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="A new directory name underneath RARS_RESULTS")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--worker", type=int, default=0)
    args = parser.parse_args()
    check(0 <= args.worker < args.workers <= 4, "Invalid worker")
    root = experiment(args.out)
    check(not (root / "blind").exists() and not (root / "report").exists(), "Sealed output")
    tasks = jobs(inventory(), False)
    check(len(tasks) == 29, "Incomplete extension")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    engine = Frozen()
    base = _base()
    print(json.dumps(base), flush=True)
    schedule = tasks[args.worker::args.workers] + [t for i, t in enumerate(tasks) if i % args.workers != args.worker]
    for task in schedule:
        place = root / task.suite / task.key
        place.mkdir(parents=True, exist_ok=True)
        with _claim(place / ".catalog.lock") as acquired:
            if acquired:
                _predict_one(engine, root, task, base)


if __name__ == "__main__":
    main()
