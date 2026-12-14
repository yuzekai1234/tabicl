"""Read training metrics from the offline SwanLab store on A800-80G-8.

Usage in the tabicl deployment:
    python scripts/export_selective_metrics.py --name recovered30 --runs a30_long

This uses the local DataStoreReader and never starts a client or uploads data.
The new directory consists of CSVs and the local run completion state. No
changes are made to the original run, its text logs or its checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from swanlab.proto.swanlab.record.v1.record_pb2 import Record
from swanlab.sdk.internal.core_python.store import DataStoreReader


# ---- Local artifacts
PROJECT = Path("/data/yzk/tabicl")
LOGS = PROJECT / "logs/selective"
OUTPUT = PROJECT / "results/selective"


def _collect(path: Path) -> tuple[list[dict], str]:
    """Parse numerical records by step, retaining all validation milestones."""
    reader = DataStoreReader()
    reader.open(path)
    steps = {}
    finish = ""
    try:
        while True:
            data = reader.scan()
            if data is None:
                break
            record = Record.FromString(data)
            if record.HasField("finish"):
                finish = str(record.finish).strip()
            if not record.HasField("scalar"):
                continue
            scalar = record.scalar
            row = steps.setdefault(scalar.step, dict(step=scalar.step))
            if scalar.key in row:
                raise ValueError(f"Repeated {scalar.key} at step {scalar.step}")
            row[scalar.key] = scalar.value.number
    finally:
        reader.close()
    if not steps:
        raise ValueError(f"No scalar records at {path}")
    return [steps[k] for k in sorted(steps)], finish


# ---- Export
def main() -> None:
    """Read exactly one immutable store per experiment."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    args = p.parse_args()
    if any(not s or s in (".", "..") or Path(s).name != s for s in [args.name, *args.runs]):
        p.error("Expected single-component run names")
    if len(set(args.runs)) != len(args.runs):
        p.error("Duplicate runs")
    output = OUTPUT / args.name
    output.mkdir(exist_ok=False, parents=True)
    for name in args.runs:
        (path,) = (LOGS / name / "swanlab").glob("run-*/run-*.swanlab")
        rows, finish = _collect(path)
        columns = ["step"] + sorted(set().union(*(r.keys() for r in rows)) - {"step"})
        with (output / f"{name}.csv").open("x", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        info = dict(run=name, records=len(rows), last_step=rows[-1]["step"], finish=finish,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with (output / f"{name}.json").open("x") as fp:
            json.dump(info, fp, indent=2)
        print(name, len(rows), "steps", rows[-1]["step"], "finish", finish, flush=True)
        for row in rows:
            if "valid/kl" in row:
                print({k: v for k, v in row.items() if k == "step" or k.startswith("valid/")}, flush=True)


if __name__ == "__main__":
    main()
