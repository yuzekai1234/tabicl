"""Screen benchmark evaluation features for possible shared sources on A800.

    python scripts/check_rars_reg_overlap.py --out paper_v2

Use no scoring labels. Report exact ordered input signatures and a more
permissive feature multiset screen. A match is not proof of a shared target
or leakage. No observations are removed, reindexed or rescored.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_reg_data import Task, file_hash, inputs, tasks
from _rars_reg_review import check, verified
from _rars_reg_run import experiment
from replay_rars_regression import mask_outcomes
from report_rars_regression import _export


# ---- Typed row signatures without using column names or category codes
@dataclass
class Inventory:
    """Two private row digests for each evaluation input, retained only in memory."""

    suite: str
    name: str
    rows: int
    width: int
    ordered: set[bytes]
    unordered: set[bytes]


def _signatures(frame: pd.DataFrame, loose: bool) -> set[bytes]:
    numeric = frame.select_dtypes(include=np.number)
    other = frame.drop(columns=numeric.columns)
    values = numeric.to_numpy(dtype="<f4" if loose else "<f8", na_value=np.nan, copy=True)
    values[values == 0.] = 0.
    values[np.isnan(values)] = np.nan
    kinds = [col in numeric for col in frame]
    tag = [numeric.shape[1], other.shape[1]] if loose else kinds
    prefix = json.dumps(tag, separators=(",", ":")).encode() + b"\0"
    if loose:
        values.sort(axis=1)
    values = np.ascontiguousarray(values)
    if other.empty:
        return {hashlib.sha256(prefix + row.tobytes()).digest() for row in values}
    signatures = set()
    for numbers, categories in zip(values, other.itertuples(index=False, name=None), strict=True):
        cells = [(False, "") if pd.isna(v) else (True, str(v)) for v in categories]
        if loose:
            cells.sort()
        suffix = json.dumps(cells, separators=(",", ":"), ensure_ascii=False).encode()
        signatures.add(hashlib.sha256(prefix + numbers.tobytes() + suffix).digest())
    return signatures


def _inventory(task: Task) -> Inventory:
    with (nullcontext() if task.suite == "dev" else mask_outcomes(task)):
        table, _ = inputs(task)
    # One full TabArena table is the union of all three query folds within a repeat.
    x = (pd.concat([table.x, table.query], ignore_index=True)
         if task.suite == "tabarena" else table.query)
    return Inventory(task.suite, task.name, len(x), x.shape[1], _signatures(x, False), _signatures(x, True))


# ---- Only evaluation features that actually occurred in development or evaluation
def _pairs(reference: list[Inventory], targets: list[Inventory], contrast: str) -> list[dict]:
    records = []
    for a in reference:
        for b in targets:
            if a.width != b.width:
                continue
            exact = len(a.ordered.intersection(b.ordered))
            possible = len(a.unordered.intersection(b.unordered))
            if exact or possible:
                records.append(dict(contrast=contrast, left_suite=a.suite, left_table=a.name,
                                    right_suite=b.suite, right_table=b.name, d=a.width,
                                    left_unique=len(a.ordered), right_unique=len(b.ordered), ordered=exact,
                                    left_relaxed=len(a.unordered), right_relaxed=len(b.unordered), relaxed=possible))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = experiment(args.out)
    check(not (root / "overlap").exists(), "Use a fresh input audit")
    _, frames = verified(root / "audit", ("by_table", "splits", "sources"))
    groups = {}
    counts = []
    for suite in ("dev", "tune", "check", "tabarena", "talent"):
        selected = [t for t in tasks(suite, 1) if t.suite != "tabarena" or t.split == "r0f0"]
        items = [_inventory(t) for t in selected]
        groups[suite] = items
        counts.extend(dict(suite=suite, name=v.name, rows=v.rows, d=v.width, unique=len(v.ordered),
                           relaxed_unique=len(v.unordered)) for v in items)
    official = groups["tabarena"] + groups["talent"]
    expected = frames["by_table"]
    check(set((v.suite, v.name) for v in official) == set(zip(expected.suite, expected.name)), "Wrong tasks")
    validation = groups["dev"] + groups["tune"] + groups["check"]
    matches = _pairs(validation, official, "development_vs_test")
    matches += _pairs(groups["tabarena"], groups["talent"], "arena_vs_talent")
    _export(root / "overlap", dict(inventory=pd.DataFrame(counts), matches=pd.DataFrame(matches)),
            dict(audit=file_hash(root / "audit/manifest.json"), verifier=file_hash(Path(__file__)),
                 official=len(official), validation=len(validation)))
    print(len(counts), "tables,", len(matches), "candidate pairs")


if __name__ == "__main__":
    main()
