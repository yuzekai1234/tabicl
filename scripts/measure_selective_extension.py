"""Time follow-up models on an explicit cohort, in isolation from the a286 study.

    python scripts/measure_selective_extension.py --name example --collection development --devices 0 \
        --points full fullcombo subset25 combolate25 combovariance25 p25 p50 --seeds 17 --repeats 3 --execute
    python scripts/measure_selective_extension.py --name example --summary example_summary
    python scripts/measure_selective_extension.py --audit --name example --out example_access
    python scripts/measure_selective_extension.py --tail --name example --out example_tail

Here --collection uci always means the six new sources of extension_295.
The synthetic source gets its own independent suite. Use --capacity for a
shape-only test with artificial features (study_selective.sh runner).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import hashlib
from pathlib import Path
import sys
from typing import Iterator
from unittest.mock import patch

import pandas as pd

import _selective_delivery as study
import _selective_extension as data
import _selective_compact_reader as readers
import audit_selective_delivery as audit
import audit_selective_tail as tail
import measure_selective_delivery as measured
import study_selective_capacity as capacity


# ---- Isolate the existing a286 worker contract and record the complete alternate path
TASKS, TABLES, MANIFEST = study._tasks, study._tables, study._manifest
VALIDATE = measured._validate
SHAPE_CHECK = capacity._verify
MEASURED = Path(measured.__file__)
CATALOG = study.scale.RESULTS / "extension_295/summary.csv"
FIXTURE = ("full", "stock", "p50", "fullcombo", "dual25", "subset25", "bareresolution25", "barevariance25",
           "fastvariance25", "treevariance25", "combovariance25", "compositeresolution25", "routedresolution50")


def _tasks(args: argparse.Namespace) -> list[dict]:
    if args.collection != "uci":
        return TASKS(args)
    meta = pd.read_csv(CATALOG)
    if set(meta.dataset) != set(data.TASKS) or len(meta) != len(data.TASKS):
        raise ValueError("Missing or duplicate extension entry")
    rows = sorted(meta.to_dict("records"), key=lambda r: -r["n"] * (r["n"] + r["q"]))
    tasks = []
    for row in rows:
        name = row["dataset"]
        real = name != "SecondaryMushroom"
        tasks.append(dict(row, suite="extension" if real else "synthetic",
                          family=name, strict_source=real, splits=1))
    return tasks


def _tables(args: argparse.Namespace, task: dict):
    if args.collection != "uci":
        yield from TABLES(args, task)
        return
    name = task["dataset"]
    batch = data.load_task(name)
    if (batch[0] != task["split"] or data._signature(*batch[-2:]) != task["row_digest"]
            or data.DIGESTS[data.TASKS[name].code] != task["archive"]
            or (len(batch[1]), len(batch[3]), batch[1].shape[1]) != (task["n"], task["q"], task["d"])):
        raise ValueError("Unexpected archive or row IDs")
    yield batch


def _manifest(args: argparse.Namespace, task: dict) -> dict:
    meta = MANIFEST(args, task)
    for file in [MEASURED, Path(data.__file__), Path(readers.__file__),
                 Path(readers.curve.__file__), Path(readers.branch.__file__)]:
        meta["hashes"][str(file.resolve())] = hashlib.sha256(file.read_bytes()).hexdigest()
    if args.collection == "uci":
        meta["hashes"][str(CATALOG)] = hashlib.sha256(CATALOG.read_bytes()).hexdigest()
    return meta


def _validate(raw: pd.DataFrame, cfg: argparse.Namespace) -> None:
    VALIDATE(raw, cfg)
    extra = raw.point.isin(readers.FULL)
    if not extra.any():
        return
    quarters = raw.point.map(lambda p: p in ("fullblend", "fullunion") or (
        study._parse(p)[1] == 25 and study._parse(p)[0] != "p"))
    same = raw[extra | quarters].groupby(["row_key", "trial"])
    if same.assigned.nunique().ne(1).any() or not quarters.any():
        raise ValueError("Full and compressed estimators fit different posterior partitions")


def _verify(table: pd.DataFrame, n: int, q: int) -> None:
    SHAPE_CHECK(table, n, q)
    same = table.point.map(lambda p: p in readers.FULL or study._parse(p)[1] == 25)
    if table[same].assigned.nunique() != 1:
        raise ValueError("Different support partitions")


@contextmanager
def _session() -> Iterator[None]:
    with ExitStack() as stack:
        stack.enter_context(patch.dict(study.ORIGINAL, dict.fromkeys(readers.FULL)))
        stack.enter_context(patch.dict(study.TERMS, dict.fromkeys(readers.ALT)))
        for obj, name, item in ((study, "_estimator", readers._estimator), (study, "_tasks", _tasks),
                                (study, "_tables", _tables), (study, "_manifest", _manifest),
                                (measured, "_validate", _validate), (measured, "__file__", __file__),
                                (capacity, "_verify", _verify), (capacity, "POINTS", FIXTURE), (capacity, "DEFAULT", (19937, 1111, 520, 5))):
            stack.enter_context(patch.object(obj, name, item))
        yield


def main() -> None:
    """Select a single isolated entry point based on the explicit operation."""
    options = {"--audit": audit.main, "--tail": tail.main, "--capacity": capacity.main}
    keys = [k for k in options if k in sys.argv[1:]]
    if len(keys) > 1:
        raise ValueError("One operation at a time")
    with _session():
        if keys:
            sys.argv.remove(keys[0])
            options[keys[0]]()
        else:
            measured.main()


if __name__ == "__main__":
    main()
