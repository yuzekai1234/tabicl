"""Audit the common predictions of the paired student and enriched full teacher.

    python scripts/audit_selective_dense_reader.py --native a220_trace --teacher a239_dev --out audit_240_dev
    python scripts/audit_selective_dense_reader.py --native a230_trace --teacher a239_full --out audit_240

Check the ordinary teacher, the teacher plus the same shallow output,
the exact K-row model, the additional outer partition budget, and shared
source fingerprints. The script never chooses a method from these scores.
"""

from __future__ import annotations

import argparse
import json
import re
from unittest.mock import patch

import numpy as np
import pandas as pd

import report_selective_mechanisms as report
import study_selective_dense_reader as reader
import study_selective_native as native


# ---- Verify every carrier and every complementary shallow fit.
def _partition(item: dict) -> dict:
    n, q = item["n"], item["q"]
    k = (n + 3) // 4
    expected = [n // 4 + (i < n % 4) for i in range(4)]
    if (item["k"] != k or item["counts"] != expected or item["rows"] != n + 4 * q
            or item["geometry"] != 3 * n or len(set(item["parts"])) != 4 or len(item["parts"]) != 4
            or not all(re.fullmatch("[0-9a-f]{64}", s) for s in [*item["parts"], item["selected"]])):
        raise ValueError("Unexpected shallow work or malformed support partition")
    return dict(
        n=n, q=q, k=k, active_sha=item["selected"], support_updates=12 * n,
        query_updates=12 * q, total_pairs=12 * n * (n + q),
        outer_rows=n + 4 * q, outer_fit=3 * n, outer_fits=4, probability_source_rows=n - k,
        repeat_feature=item["repeats"],
    )


def _audit(name: str, compared: pd.DataFrame) -> pd.DataFrame:
    source = native.RUNS / name
    records = []
    for path in sorted(source.glob("partition_*.jsonl")):
        records.extend(_partition(json.loads(line)) for line in path.read_text().splitlines())
    expected = ["n", "q", "k", "active_sha"]
    visits = pd.DataFrame(records)
    if not len(visits):
        raise ValueError("Missing shallow partitions")
    # The same seed may select identical masks on duplicate source rows.
    # Verify multiplicities, never assume that the hash is globally unique.
    left = visits[expected].value_counts().sort_index()
    right = compared[expected].value_counts().sort_index()
    if not left.equals(right):
        raise ValueError("Mismatch between stored K and the partition record")
    return visits


def main() -> None:
    """Export cross-run gaps on the same trials and rows."""
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("native", "teacher", "out"):
        parser.add_argument("--" + option, required=True)
    args = parser.parse_args()
    if not all(re.fullmatch("[A-Za-z0-9_-]+", s) for s in vars(args).values()):
        parser.error("Invalid run name")
    main_frames, primary = report._load("native", args.native)
    with patch.object(native, "_traces", reader._traces), patch.dict(report.REQUIRED, teacher=reader.ARMS):
        frames, teacher = report._load("teacher", args.teacher)
    for key, value in primary["hashes"].items():
        if not key.endswith("step-128.ckpt") and teacher["hashes"].get(key) != value:
            raise ValueError(f"Mismatched source: {key}")
    matches = []
    for tag in ("dual", "dense", "fullblend"):
        a = main_frames["native." + tag].reset_index(drop=True)
        b = report._align(a, frames["teacher." + tag])
        keys = ["updates", "query_updates", "summaries", "calls", "selected", "k"]
        # The dense reference is paired with K for matching purposes, its
        # measured updates and selected count in the original trace remain N.
        if not np.array_equal(a[keys].to_numpy(), b[keys].to_numpy()):
            raise ValueError("Mismatched deep work for identical arms")
        row = a[report.KEYS].copy().assign(arm=tag)
        for key in report.QUALITY:
            if not np.array_equal(a[key].isna(), b[key].isna()):
                raise ValueError("Unpaired metric")
            row["gap_" + key] = (a[key] - b[key]).abs()
        matches.append(row)
    parity = pd.concat(matches, ignore_index=True)
    visits = _audit(args.teacher, frames["teacher.dual"])
    out = native.RUNS / args.out
    out.mkdir(exist_ok=False)
    parity.to_csv(out / "parity.csv", index=False, mode="x")
    visits.to_csv(out / "visits.csv", index=False, mode="x")
    summary = parity.groupby("arm").agg({
        **{"gap_" + key: "max" for key in report.QUALITY}, "active_sha": "size",
    })
    summary.to_csv(out / "summary.csv", mode="x")
    print(summary.to_string())


if __name__ == "__main__":
    main()
