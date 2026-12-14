"""Report the same-evidence controls after the main frozen score ledger is ready.

    python scripts/report_rars_append.py --out results/value/append/report
    python scripts/report_rars_append.py --audit-only

No model or training-array load is necessary. Costs come from verified shape
traces on the concatenated inputs, retaining all source and calibration costs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_value_ledger import KEYS, METRICS, SEEDS
from audit_rars_append import HIDDEN, INPUT, REFS
from report_rars_value import ROOT, compare, reduce_draws, stability, summary

PARENTS = ("full", "v2", "raw", "prior", "direct", "write", "late", "proposed", "reverse", "shuffled")
ARMS = (*INPUT, *(k + "_only" for k in INPUT), *HIDDEN)
JOIN = [*KEYS, "idx", "d", "features", "trial", "k", "neural", "seed", "code", "assigned", "raw_hash", "folds",
        "both_evidence_hash", "both_prior_hash", "both_output_hash"]
PATH = ROOT / "results" / "value"


# ---- Compare identities before averaging any draws
def collect(root: Path, primary: Path, partial: bool = False) -> pd.DataFrame:
    """Match every original and fixed-order record by digest and numeric scores."""
    rows = []
    for i in range(1340):
        path = root / "append" / f"{i}.json"
        if partial and not path.exists():
            continue
        obj = json.loads(path.read_text())
        if obj["meta"]["idx"] != i or tuple(s["trial"] for s in obj["rows"]) != SEEDS:
            raise ValueError(("Wrong case or trial", i))
        for row in obj["rows"]:
            if row["weight"] != .60 or set(row["costs"]) != set(INPUT):
                raise ValueError("Incorrect intervention")
            raw = {**obj["meta"], **row}
            for key in ("evidence", "prior", "output"):
                raw["both_" + key + "_hash"] = row[key]
            rec = {key: raw[key] for key in JOIN}
            for tag in (*ARMS, "late", "proposed", "write"):
                for metric in METRICS:
                    rec[f"{tag}_{metric}"] = row["metrics"][tag][metric]
            for tag in INPUT:
                rec[f"{tag}_neural"] = row["costs"][tag]
            rows.append(rec)
    if not rows:
        raise ValueError("No completed interventions")
    if not (primary / "roundoff.csv").is_file():
        raise ValueError("Requires the complete fixed-order main report")
    ref = pd.read_csv(primary / "draws.csv", dtype={"split": str})
    keys = [f"{tag}_{metric}" for tag in (*PARENTS, "rotation") for metric in (*METRICS, "flops")]
    merged = pd.DataFrame(rows).merge(ref[JOIN + keys], on=JOIN, how="inner", validate="1:1", suffixes=("_new", ""))
    if len(merged) != len(rows) or (not partial and len(merged) != 4020):
        raise ValueError(("Missing treatment or unmatched context", len(merged), len(rows)))
    for tag in REFS:
        for metric in METRICS:
            wanted = f"{tag}_{metric}"
            replay = "joint_perm_" + metric if tag == "rotation" else wanted + "_new"
            if not np.allclose(merged[wanted], merged[replay], atol=1.e-12, rtol=0.):
                raise ValueError(("Unmatched comparator", replay))
            if tag != "rotation":
                del merged[replay]
    for tag in HIDDEN:
        merged[tag + "_flops"] = merged.proposed_flops
    for tag in INPUT:
        # Standardization and marginalization are elementwise/gather/reduction only.
        cost = merged.late_flops - merged.neural + merged[tag + "_neural"]
        if (cost < merged.late_flops).any():
            raise ValueError("Uncharged augmentation")
        merged[tag + "_flops"] = cost
        merged[tag + "_only_flops"] = cost
    return merged


def main() -> None:
    """Separate matched empty-column comparisons from the unmodified native comparator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PATH)
    parser.add_argument("--primary", type=Path, default=PATH / "fixed" / "first")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    draws = collect(args.root, args.primary, args.audit_only)
    print("verified", len(draws))
    if args.audit_only:
        return
    if not args.out:
        parser.error("New output folder required")
    folds, tables = reduce_draws(draws)
    pairs = [(t, u) for t in ("late", "proposed") for u in (*INPUT, *HIDDEN)]
    pairs += [(t, u + "_only") for t in ("prior", "write") for u in INPUT]
    pairs += [(x + s, y + s) for x, y in (("zeros", "posterior"), ("zeros", "logratio"), ("empty", "triple"))
              for s in ("", "_only")]
    pairs += [("split_perm", "joint_perm"), ("support_sign", "proposed"), ("row_sign", "proposed"),
              ("joint_perm", "proposed"), ("reverse", "proposed"), ("shuffled", "proposed")]
    by, persistent = stability(draws, folds, [("late", k) for k in (*INPUT, *HIDDEN)])
    frames = dict(draws=draws, splits=folds, tables=tables, summary=summary(tables, PARENTS + ARMS),
                  paired=compare(tables, pairs), stability=by, persistence=persistent)
    args.out.mkdir(exist_ok=False)
    for name, data in frames.items():
        data.to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
