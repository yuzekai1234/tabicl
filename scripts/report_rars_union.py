"""Align the unified classification trial with all applicable locked controls.

    python scripts/report_rars_union.py --audit-only
    python scripts/report_rars_union.py --verify-logits --out results/value/union/report

The ledger includes one full cold observation path per row, regardless of
which observations were reused within and across paired experiments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_value_ledger import KEYS, METRICS, SEEDS, _values
from report_rars_compact import _costs
from report_rars_value import compare, reduce_draws, resources, stability, summary
from study_rars_union import ABLATIONS, ARMS, CORE, ROOT, WEIGHTS
from study_rars_value import fingerprint


# ---- Preserve both prior strong versions, the selection ladder and the independent readout
SOURCES = {
    "frame/report": dict(full="full", v2="v2", locked="locked", locked_late="locked_late", forest="forest",
                         raw="raw", prior="prior", frame="proposed", frame_late="late", frame_write="write"),
    "fixed/compact_report": dict(compact="compact_proposed", forest_late="forest_late", forest_write="forest_write",
                                  forest_direct="forest_direct"),
    "fixed/report": dict(full_sparse="full_sparse", initial="initial", raw_legacy="raw_legacy", v2late="v2late"),
}
PARENTS = tuple(name for specs in SOURCES.values() for name in specs if name not in CORE)
JOIN = [*KEYS, "idx", "d", "features", "trial", "k", "seed", "code", "assigned", "raw_hash", "folds"]
BASIC = [("late", "proposed"), ("prior", "write"), ("frame", "proposed"), ("forest", "proposed"),
         ("frame_same", "proposed"), ("dictionary", "proposed"), ("shuffle", "proposed"), ("full", "proposed")]
PAIRS = BASIC + [(t, "proposed") for t in ("raw", "direct", "locked", "v2", "late65", "compact", "write")]
PAIRS += [("initial", "raw_legacy"), ("raw_legacy", "raw"), ("raw", "prior"), ("prior", "late"),
          ("raw", "write"), ("full", "late"), ("full", "write"), ("full", "full_sparse"),
          ("forest_late", "late"), ("frame_late", "late"), ("forest", "dictionary"),
          ("forest_direct", "direct"), ("forest_late", "forest"), ("frame_late", "frame")]
PAIRS += [(s, "proposed") for s in ABLATIONS if (s, "proposed") not in BASIC]
PAIRS += [("late", s) for s in ABLATIONS] + [(s+"_write", "write") for s in ABLATIONS]
PAIRS += [(f"late{w}", f"proposed{w}") for w in WEIGHTS]


def _join(df: pd.DataFrame, root: Path) -> pd.DataFrame:
    """Require exact key, row, native logit and assignment matches with earlier ledgers."""
    for source, specs in SOURCES.items():
        keys = JOIN.copy()
        if source == "frame/report":
            keys += ["prior_score_hash", "raw_score_hash"]
        if source == "fixed/compact_report":
            keys += ["forest_field_hash"]
        renamed = {old+"_"+metric: name+"_"+metric for name, old in specs.items()
                   for metric in (*METRICS, "flops")}
        old = pd.read_csv(root / source / "draws.csv", dtype={"split": str}, usecols=keys+list(renamed))
        if len(old) != 4020:
            raise ValueError(("Incomplete historical ledger", source))
        frame = df.merge(old.rename(columns=renamed), on=keys, validate="1:1", suffixes=("", "_old"))
        if len(frame) != len(df):
            raise ValueError(("Unmatched trials", source, len(df), len(frame)))
        for k in renamed.values():
            if k+"_old" in frame and not np.allclose(frame[k], frame.pop(k+"_old"), rtol=0, atol=1.e-12):
                raise ValueError(("Different matched score or cost", source, k))
        df = frame
    return df


def _receipt(meta: dict, source: dict, row: dict) -> tuple[dict, dict]:
    stages = dict(source["stages"], forest=row["calibration"])
    if stages["forest"]["matmul"] != source["stages"]["forest"]["matmul"]:
        raise ValueError("Changed calibration shape")
    draw = dict(source, stages=stages, forest=dict(write=row["writes"]["proposed"]))
    bill = dict(_costs(meta, draw, "forest"), variant="union")
    values = _values(row["metrics"], ARMS)
    values["extended"] = bill["extended"]
    values["raw_flops"] = values["prior_flops"] = bill["selection"] + bill["neural"]
    values["direct_flops"] = bill["late"] - bill["neural"]
    values["proposed_flops"] = values["write_flops"] = bill["proposed"]
    values["late_flops"] = bill["late"]
    for w in WEIGHTS:
        for name in ("late", "proposed"):
            values[f"{name}{w}_flops"] = values[name+"_flops"]
    for name in ABLATIONS:
        cost = bill["late"] + sum(s.get("matmul", 0) for s in row["writes"][name].values())
        values[name+"_flops"] = values[name+"_write_flops"] = cost
    return bill, values


# ---- Audit all on/off pairs and the archived outputs
def collect(root: Path, folder: Path, partial: bool, verify: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every available comparison. Only allow scoring with complete coverage."""
    records, bills = [], []
    for idx in range(1340):
        path = folder / f"{idx}.json"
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
            tags = ("trial", "k", "seed", "code", "assigned", "raw_hash", "folds", "selection", "neural")
            cert = {k: row[k] for k in tags}
            if any(row[k] != fixed[k] or row[k] != source[k] for k in tags) or row["k"] != (meta["n"]+3)//4:
                raise ValueError(("Support identity or size changed", idx))
            if row["direct_weight"] != .6 or row["groups"] != 5:
                raise ValueError("Wrong readout")
            if (row["old_field"] != fixed["certificates"]["forest"]["field"]
                    or row["old_late"] != fixed["hashes"]["forest_late"]):
                raise ValueError("Different historical calibration")
            cert.update(forest_field_hash=row["old_field"], forest_late_hash=row["old_late"],
                        evidence_hash=row["field"], weight=row["direct_weight"])
            n_heads = 1 + int(meta["c"] > 10)
            if (set(row["hashes"]) != set(ARMS) or len(row["message"]) != n_heads
                    or len(row["trace"]) != n_heads or set(row["writes"]) != {"proposed", *ABLATIONS}):
                raise ValueError("Incomplete treatment trace")
            if row["hashes"]["direct"] != row["output"] or row["hashes"]["raw"] != fixed["hashes"]["raw"]:
                raise ValueError("Different raw or direct branch")
            if verify:
                dest = folder / "logits" / f"{idx}_{row['trial']}.pt"
                stored = torch.load(dest, weights_only=True, map_location="cpu")
                if set(stored) != set(CORE) or any(fingerprint(x) != row["hashes"][a] for a, x in stored.items()):
                    raise ValueError(("Stored scores did not match", idx, row["trial"]))
            cert.update({name+"_score_hash": row["hashes"][name] for name in CORE})
            cert.update({side+"_scale": np.mean([v[side] for v in row["trace"]]) for side in ("train", "query")})
            cert["native_views"] = "|".join(t["view"] for t in row["trace"])
            cert["displacements"] = "|".join(row["message"].values())
            receipt, values = _receipt(meta, source, row)
            bills.append(receipt)
            records.append(dict(**meta, **cert, **values))

    if not records or (not partial and len(records) != 4020):
        raise ValueError("Missing ledger records")
    result = _join(pd.DataFrame(records), root)
    if not np.isfinite(result.select_dtypes("number")).all().all():
        raise ValueError("Invalid statistics")
    return result, pd.DataFrame(bills)


def main() -> None:
    """Averaging, paired diagnostics, and stability under the public evaluation protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT.parent)
    parser.add_argument("--folder", type=Path, default=ROOT)
    parser.add_argument("--verify-logits", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    draws, bills = collect(args.root, args.folder, args.audit_only, args.verify_logits)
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
