"""Match class-centered frame interventions to the fixed single-calibration control.

    python scripts/report_rars_frame.py --out results/value/frame/report
    python scripts/report_rars_frame.py --audit-only
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_frame_write import CONTROLS
from _rars_value_ledger import KEYS, METRICS, SEEDS, _values
from report_rars_compact import _costs
from report_rars_value import compare, reduce_draws, resources, stability, summary
from study_rars_frame_full import ARMS, CORE, ROOT, WEIGHTS

PARENTS = ("full", "v2", "locked", "locked_late", "forest")
LABELS = {"full": "full", "v2": "v2", "locked": "proposed", "locked_late": "late", "forest": "forest_proposed"}
MATCH = {
    "raw": "raw", "prior": "prior", "direct": "compact_direct", "dictionary_write": "compact_write",
    "dictionary": "compact_proposed", "late": "compact_late", "late65": "compact_late65",
}
JOIN = [*KEYS, "idx", "d", "features", "trial", "k", "seed", "code", "assigned", "raw_hash", "folds",
        "compact_field_hash", "compact_output_hash"]
BASIC = [("late", "proposed"), ("prior", "write"), ("dictionary", "proposed"),
         ("sum_only", "proposed"), ("shuffle", "proposed"), ("full", "proposed")]
PAIRS = BASIC + [(t, "proposed") for t in ("raw", "direct", "locked", "v2", "forest", "late65")]
PAIRS += [(s, "proposed") for s in CONTROLS if (s, "proposed") not in BASIC]
PAIRS += [("late", s) for s in CONTROLS] + [(s+"_write", "write") for s in CONTROLS]
PAIRS += [(f"late{w}", f"proposed{w}") for w in WEIGHTS]


# ---- Ledger and strict draw alignment
def _bill(meta: dict, draw: dict, phase: dict) -> dict:
    # Charge the one cold recipe, including the three U fits even if terms were cached.
    source = {**draw, "compact": dict(write=phase)}
    bill = _costs(meta, source, "compact")
    return dict(bill, variant="frame")


def collect(root: Path, frame: Path, primary: Path, partial: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recover exact costs from the observed map shapes, without charging other treatments."""
    records, bills = [], []
    for idx in range(1340):
        path = frame / f"{idx}.json"
        if partial and not path.is_file():
            continue
        item = json.loads(path.read_text())
        orig = json.loads((root / "compact" / "scores" / path.name).read_text())
        stable = json.loads((root / "fixed" / "stable" / path.name).read_text())
        meta = item["meta"]
        if orig["meta"] != meta or stable["meta"] != meta or meta["idx"] != idx:
            raise ValueError(("Unmatched split", idx))
        if tuple(r["trial"] for r in item["rows"]) != SEEDS:
            raise ValueError(("Wrong trials", idx))
        for row, source, fixed in zip(item["rows"], orig["rows"], stable["rows"], strict=True):
            fields = ("trial", "k", "seed", "code", "assigned", "raw_hash", "folds", "selection", "neural")
            cert = {k: row[k] for k in fields}
            if any(row[k] != fixed[k] or row[k] != source[k] for k in fields):
                raise ValueError("Support identity changed")
            if row["direct_weight"] != .6 or row["groups"] != 5:
                raise ValueError("Wrong readout")
            for k in ("field", "output"):
                if row[k] != fixed["certificates"]["compact"][k]:
                    raise ValueError("Different calibrated evidence")
                cert["compact_"+k+"_hash"] = row[k]
            if set(row["hashes"]) != set(ARMS) or len(row["message"]) != (1 + int(meta["c"] > 10)):
                raise ValueError("Incomplete treatment trace")
            if row["hashes"]["direct"] != row["output"]:
                raise ValueError("Different direct branch")
            for k in ("raw", "dictionary", "late"):
                if row["hashes"][k] != fixed["hashes"][MATCH[k]]:
                    raise ValueError("Original logits changed")
            cert.update({name+"_score_hash": row["hashes"][name] for name in CORE})
            values = _values(row["metrics"], ARMS)
            receipt = _bill(meta, source, row["writes"]["frame"])
            bills.append(receipt)
            values["extended"] = receipt["extended"]
            values["proposed_flops"] = values["write_flops"] = receipt["proposed"]
            values["late_flops"] = receipt["late"]
            for w in WEIGHTS:
                for name in ("late", "proposed"):
                    values[f"{name}{w}_flops"] = values[name+"_flops"]
            for name in CONTROLS:
                write = sum(s["matmul"] for s in row["writes"][name].values())
                if write*(5 if name == "logarithm" else 1) != receipt["write"]:
                    raise ValueError("Width discrepancy")
                cost = receipt["late"] + write
                values[name+"_flops"] = values[name+"_write_flops"] = cost
            records.append(dict(**meta, **cert, **values))

    extra = pd.DataFrame(records)
    primary = pd.read_csv(primary / "draws.csv", dtype={"split": str})
    copy = {name+"_"+metric: ref+"_"+metric for name, ref in {**LABELS, **MATCH}.items()
            for metric in (*METRICS, "flops")}
    frame = primary[JOIN].copy()
    for label, old in copy.items():
        frame[label] = primary[old]
    result = extra.merge(frame, on=JOIN, validate="1:1", suffixes=("", "_old"))
    if len(result) != len(records) or (not partial and len(records) != 4020):
        raise ValueError("Missing or duplicated ledger records")
    for k in copy:
        if k+"_old" in result:
            if not np.allclose(result[k], result.pop(k+"_old"), rtol=0, atol=1.e-12):
                raise ValueError(("Different matched score or cost", k))
    return result, pd.DataFrame(bills)


def main() -> None:
    """Averaging, paired diagnostics, and stability under the public evaluation protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT.parent)
    parser.add_argument("--frame", type=Path, default=ROOT)
    parser.add_argument("--primary", type=Path, default=ROOT.parent / "fixed" / "compact_report")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    draws, bills = collect(args.root, args.frame, args.primary, args.audit_only)
    print("Verified", len(draws))
    if args.audit_only:
        return
    if not args.out:
        parser.error("--out is required")
    splits, tables = reduce_draws(draws)
    stable, persist = stability(draws, splits, BASIC)
    results = dict(draws=draws, bills=bills, splits=splits, tables=tables, summary=summary(tables, PARENTS+ARMS),
                   paired=compare(tables, PAIRS), resources=resources(bills, tables),
                   stability=stable, persistence=persist)
    args.out.mkdir(exist_ok=False)
    for name, data in results.items():
        data.to_csv(args.out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
