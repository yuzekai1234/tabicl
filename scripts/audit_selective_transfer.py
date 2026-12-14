"""Join traced causal controls to independently timed K-row estimators.

On the A800, with one set of precision, checkpoints, and support/query sets:
    python scripts/audit_selective_transfer.py --native a218_trace \
        --runs a218_wall_long_longdev --out audit_218

The timed seed(s) can be a subset of the registered inference seeds.
Never infer K identity from K alone. Use the recorded ordered SHA-256 values,
including the readout-only partition of a full neural context. Output gaps
are numerical checks, not additional independent observations.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

import study_selective_native as trace
import summarize_selective_scale as scale


# ---- Correspondence is declared before reading measured scores
PROFILES = {"bp1250": "1/8", "f25": "1/4", "f50": "1/2"}
FOLD = "a1_sample_codesfold_4096_first/1/"
BASE = "t1_codes_first/1/0"
ARMS = {FOLD + budget: ("dual", profile) for budget, profile in PROFILES.items()}
ARMS.update({
    f"a1_sample_codes{reader}_4096_first/1/f25": (arm, "1/4")
    for reader, arm in [
        ("cut", "subset"), ("count", "count"), ("foldbase", "late"),
        ("foldplain", "both"), ("foldshift", "shift"),
    ]
})
ARMS["t1_codesfold_first/1/0"] = ("fullblend", "1/4")
MATCH = [*trace.MASK, "row_key", "arm", *scale.SHAPE]


def _arms(reader: str) -> dict[str, tuple[str, str]]:
    if reader not in ("fold", "paired"):
        raise ValueError("Use folded K calibration")
    # The full control has no write. Its readout is identical under both rules.
    return {key.replace("sample_codesfold", "sample_codes" + reader): arm for key, arm in ARMS.items()}


def _reconcile(measured: pd.DataFrame, pairs: pd.DataFrame, reader: str = "fold") -> pd.DataFrame:
    """Validate identities at the split level and report gaps in their natural units."""
    arms = _arms(reader)
    expected = set(arms) | {BASE}
    wall = measured[measured.point.isin(expected)].copy()
    if (wall.empty or set(wall.precision) != {"amp"} or wall.duplicated(scale.KEYS + ["point"]).any()
            or not wall.groupby(scale.KEYS).size().eq(len(expected)).all()):
        raise ValueError("Need every registered operating point on the same inputs")
    baseline = wall[wall.point == BASE].set_index(scale.KEYS)[scale.QUALITY].add_prefix("full_")
    wall = wall[wall.point != BASE].join(baseline, on=scale.KEYS, validate="many_to_one")
    wall["arm"] = wall.point.map(lambda s: arms[s][0])
    wall["profile"] = wall.point.map(lambda s: arms[s][1])
    causal = pairs[(pairs.reference == "dense") & pairs.point.isin(wall.arm)].rename(columns={"point": "arm"})
    keep = MATCH + ["active_sha", "selected", "updates", "query_updates", "summaries", "k"]
    keep += scale.QUALITY + ["ref_" + s for s in scale.QUALITY]
    joint = wall.merge(causal[keep], on=MATCH, how="left", validate="one_to_one", suffixes=("", "_trace"))
    if (joint.active_sha.isna().any() or not joint.selection_sha.eq(joint.active_sha).all()
            or not joint.k_trace.eq(joint.support_slots).all() or not joint.actual_views.eq(1).all()
            or not joint.contexts.eq(1).all() or not joint.probes.eq(0).all()
            or not joint.updates.eq(joint.support_slots * 12).all()
            or not joint.query_updates.eq(joint.q * 12).all() or not joint.summaries.eq(0).all()):
        raise ValueError("Mismatched ordered K, input split or layer ledger")
    for s in scale.QUALITY:
        factor = 100 if s in ("auc", "acc") else 1
        joint["gap_" + s] = (joint[s] - joint[s + "_trace"]).abs() * factor
        joint["gap_full_" + s] = (joint["full_" + s] - joint["ref_" + s]).abs() * factor
    gaps = joint.filter(regex="^gap_")
    if not np.isfinite(gaps).all().all():
        raise ValueError("Missing metric")
    return joint


# ---- Frozen scale grid and complete repeated traces
def _evaluate(native: str, runs: list[str]) -> tuple[pd.DataFrame, dict]:
    raw, meta = trace._read(native)
    settings = meta["args"]
    if (settings["reader"] not in ("fold", "paired") or settings["memory"] != "wide" or settings["encoder"] != "first"
            or settings["selectors"] != ["sample"] or set(settings["profiles"]) != set(PROFILES.values())):
        raise ValueError("Requires the single-view three-budget fold study")
    causal = trace._paired(raw, settings)
    walls, configs = [], {}
    seeds = None
    for name in runs:
        wall, cfg = scale._read(name)
        args = cfg["args"]
        if (not args["timed"] or args["modes"] != ["amp"] or args["seed"] != settings["seed"]
                or args["train_cap"] or args["query_cap"] or args["preloaded"]
                or args["sample_seeds"] != (seeds or args["sample_seeds"])
                or not set(args["sample_seeds"]).issubset(settings["sample_seeds"])
                or any(meta["hashes"].get(k) != v for k, v in cfg["hashes"].items())):
            raise ValueError("Mismatched execution, seeds, checkpoint or implementation")
        seeds = args["sample_seeds"]
        configs[name] = cfg
        walls.append(wall)
    data = pd.concat(walls, ignore_index=True)
    key = [*trace.INDEX, "row_key"]
    expected = raw[key].drop_duplicates().sort_values(key, ignore_index=True)
    actual = data[key].drop_duplicates().sort_values(key, ignore_index=True)
    if not expected.equals(actual):
        raise ValueError("Unmatched split coverage")
    return _reconcile(data, causal, settings["reader"]), dict(trace=meta, timing=configs)


def main() -> None:
    """Export all comparisons before reducing the maximum numerical discrepancy."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", required=True)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if (len(args.runs) != len(set(args.runs))
            or not all(re.fullmatch("[a-zA-Z0-9_-]+", x) for x in [args.native, *args.runs, args.out])):
        p.error("Use distinct runs and a fresh output directory")
    audit, cfg = _evaluate(args.native, args.runs)
    gaps = audit.filter(regex="^gap_").columns.tolist()
    keys = ["suite", "profile", "arm"]
    summary = audit.groupby(keys, as_index=False).agg({
        **{field: "max" for field in gaps}, "selection_sha": "size", "dataset": "nunique",
    }).rename(columns={"selection_sha": "observations", "dataset": "tables"})
    dst = scale.RESULTS / args.out
    dst.mkdir(exist_ok=False)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    summary.to_csv(dst / "summary.csv", mode="x", index=False)
    audit.to_csv(dst / "pairs.csv", mode="x", index=False)
    print(f"Matched {len(audit)} ordered selections across {len(audit[trace.INDEX].drop_duplicates())} splits.")
    print(audit[gaps].max().to_string())


if __name__ == "__main__":
    main()
