"""Produce a compact, predeclared scorecard from audited native and timed runs.

A800, conda tabicl, e.g.
    python scripts/report_selective_transfer.py --native a220_trace \
        --runs a219_wall_long_longdev --out report_224

One row per table and support fraction, including every fold, every causal
seed and all timed repetitions. Summaries use distinct sources as a separate
sensitivity analysis. Statistical units never include folds, repeated timings
or support draws from the same task. Log loss stays in natural units.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

import audit_selective_transfer as audit
import match_selective_scale as match
import study_selective_native as trace
import summarize_selective_scale as scale


# ---- Exact cross-run keys and signed differences
TASK = [*trace.INDEX, "row_key"]
UNIT = [*TASK, "profile"]
TABLE = [*scale.TABLE, "profile", "band"]
PRIMARY = ("auc", "logloss")
REFERENCES = ("subset", "count", "late", "shift", "wrongdual", "mismatchdual", "fullblend",
              "shallow", "global", "delta", "suppdual", "querydual", "baredual", "only")


def _causal(pairs: pd.DataFrame) -> pd.DataFrame:
    """Every subject and counterfactual have the same K identity even if compute differs."""
    group = [*UNIT, "sample_seed", "active_sha"]
    pairs = pairs[pairs.point == "dual"]
    base = pairs[pairs.reference == "dense"].copy()
    for ref in REFERENCES:
        other = pairs[pairs.reference == ref].set_index(group)
        keys = ["d_auc", "d_logloss"]
        base = base.join(other[keys].add_suffix("_vs_" + ref), on=group, validate="one_to_one")
    if base.filter(regex="_vs_").isna().any().any():
        raise ValueError("Require the complete paired controls including --original_delta")
    return base


def _wall(raw: pd.DataFrame) -> pd.DataFrame:
    """The optimized and stock denominators are both measured afresh on these inputs."""
    names = {key: value[1] for key, value in audit._arms("paired").items() if value[0] == "dual"}
    subset = raw[raw.point.isin(names)]
    if (set(subset.point) != set(names) or subset.duplicated(scale.KEYS + ["point"]).any()
            or not subset.groupby(scale.KEYS).size().eq(len(names)).all()):
        raise ValueError("Missing or duplicated measured fraction")
    measured = subset[scale.KEYS + ["point", "fit_ms", "predict_ms", "cold_ms", "repeat_ms", "peak_mib"]].copy()
    measured["profile"] = measured.point.map(names)
    for suffix, point in (("full", audit.BASE), ("stock", "dense/1/0")):
        ref = raw[raw.point == point].set_index(scale.KEYS)
        keys = ["cold_ms", "peak_mib", *PRIMARY]
        measured = measured.join(ref[keys].add_prefix(suffix + "_"), on=scale.KEYS, validate="many_to_one")
        measured["log_speed_" + suffix] = np.log(measured[suffix + "_cold_ms"] / measured.cold_ms)
    if not np.isfinite(measured.select_dtypes("number")).all().all():
        raise ValueError("Unmatched full-context measurement")
    # Match by observed wall time alone at the measured seeds. Do not compare
    # the five-seed result with a control timed at a single seed.
    query = raw[raw.point.isin(names) | raw.method.isin(("t1_codessample_first", "t1_codes_first"))]
    matches = match._match(query)
    for rule in ("within_10pct", "affordable", "same_slots"):
        take = matches[(matches.metric == "cold_ms") & (matches.control == "sample") & (matches.rule == rule)].copy()
        take["profile"] = take.candidate.map(names)
        fields = ["matched", "reference_slots", "d_auc", "d_logloss", "log_speed"]
        key = scale.KEYS + ["profile"]
        measured = measured.join(take.set_index(key)[fields].add_prefix(rule + "_"), on=key, validate="one_to_one")
        if measured[rule + "_matched"].isna().any():
            raise ValueError("Missing matching decision")
    return measured


def _join(causal: pd.DataFrame, wall: pd.DataFrame) -> pd.DataFrame:
    """Pair endpoints by the same split, without replicating a latency study as new data."""
    per_split = wall.groupby(UNIT).mean(numeric_only=True).drop(columns=["sample_seed", "seed"])
    data = causal.join(per_split, on=UNIT, validate="many_to_one")
    if data.cold_ms.isna().any() or len(data[UNIT].drop_duplicates()) != len(per_split):
        raise ValueError("Incomplete paired timings")
    data["d_auc_stock"] = 100 * (data.auc - data.stock_auc)
    data["d_logloss_stock"] = data.logloss - data.stock_logloss
    data["band"] = np.where(data.n >= 16384, "long", "medium")
    keep = ["n", "q", "d", "classes", "k", "slots", "single_states", "single_pairs", "updates", "query_updates",
            "summaries", "auc", "logloss", "ref_auc", "ref_logloss", "d_auc_stock", "d_logloss_stock",
            "d_auc", "d_logloss", "d_acc", "d_ece", "d_brier", "d_tail_logloss", *per_split.columns]
    keep.extend(col for col in data if "_vs_" in col)
    splits = data.groupby(TABLE + ["split"], as_index=False)[keep].mean()
    tables = splits.groupby(TABLE, as_index=False)[keep].mean()
    counts = data.groupby(TABLE, as_index=False).agg(
        seeds=("sample_seed", "nunique"), splits=("split", "nunique"),
        worst_draw=("d_auc", "min"), best_draw=("d_auc", "max"),
    )
    # Average folds before describing the variation between support seeds.
    avg = data.groupby(TABLE + ["sample_seed"], as_index=False).d_auc.mean()
    spread = avg.groupby(TABLE, as_index=False).agg(seed_sd=("d_auc", "std"))
    return tables.merge(counts, on=TABLE, validate="one_to_one").merge(spread, on=TABLE, validate="one_to_one")


# ---- Complete-family summaries and uncertainty
RULES = ("within_10pct", "affordable", "same_slots")


def _reduce(frame: pd.DataFrame, family: bool) -> pd.DataFrame:
    """A time match counts only if every contributing row has a control."""
    frame = frame.copy()
    for rule in RULES:
        coverage = rule + "_matched"
        frame[coverage] = frame[coverage].eq(1.)
        for field in ("reference_slots", "d_auc", "d_logloss", "log_speed"):
            key = rule + "_" + field
            frame[key] = frame[key].where(frame[coverage])
    if not family:
        return frame
    subset = frame[frame.strict_source]
    out = subset.groupby("family", as_index=False).mean(numeric_only=True)
    out["dataset"] = out.family
    return _reduce(out, False)


def _stats(units: pd.DataFrame, draws: int) -> dict:
    if units.empty:
        raise ValueError("No independent units")
    x = units.d_auc
    result = dict(
        units=len(x), wins=int((x > 0).sum()), losses_01=int((x < -.1).sum()),
        losses_02=int((x < -.2).sum()), losses_05=int((x < -.5).sum()), losses_1=int((x < -1.).sum()),
        median=float(x.median()), worst=float(x.min()), worst_task=units.loc[x.idxmin(), "dataset"],
        best=float(x.max()), best_task=units.loc[x.idxmax(), "dataset"],
        slower=int((units.log_speed_full < 0.).sum()),
        joint=int(((x >= -.2) & (units.log_speed_full > 0.)).sum()),
        all_but_best=float(x.sort_values().iloc[:-1].mean()) if len(x) > 1 else np.nan,
        all_but_two=float(x.sort_values().iloc[:-2].mean()) if len(x) > 2 else np.nan,
        tail_units=int(units.d_tail_logloss.notna().sum()),
        total_speed_full=units.full_cold_ms.sum() / units.cold_ms.sum(),
        total_speed_stock=units.stock_cold_ms.sum() / units.cold_ms.sum(),
    )
    keys = ["slots", "single_states", "single_pairs", "d_auc", "d_logloss", "d_auc_stock", "d_logloss_stock",
            "d_acc", "d_brier", "d_ece", "d_tail_logloss", "auc", "logloss", "stock_auc", "stock_logloss",
            "ref_auc", "ref_logloss", "cold_ms", "full_cold_ms", "stock_cold_ms", "log_speed_full",
            "log_speed_stock", "peak_mib", "full_peak_mib", "stock_peak_mib", "seed_sd"]
    keys.extend(name for name in units if "_vs_" in name)
    for rule in RULES:
        result[rule + "_units"] = int(units[rule + "_matched"].sum())
        keys.extend(rule + "_" + f for f in ("d_auc", "d_logloss", "reference_slots", "log_speed"))
    for key in keys:
        values = units[key].dropna().to_numpy()
        if not len(values):
            continue
        geometric = key.startswith("log_speed") or key.endswith("_log_speed")
        name = key.replace("log_speed", "speed")
        fn = np.exp if geometric else lambda v: v
        result[name] = fn(values.mean())
        if (key.startswith(("d_auc", "d_logloss")) or geometric) and len(values) >= 2:
            idx = np.random.default_rng(1789).integers(len(values), size=(draws, len(values)))
            low, high = fn(np.quantile(values[idx].mean(1), [.025, .975]))
            result[name + "_lo"], result[name + "_hi"] = low, high
    return result


def _summaries(tables: pd.DataFrame, draws: int) -> pd.DataFrame:
    results = []
    for (band, profile), group in tables.groupby(["band", "profile"]):
        scopes = [(suite, _reduce(block, False)) for suite, block in group.groupby("suite")]
        if set(group.suite) == {"tabarena", "talent"}:
            scopes.append(("strict_source", _reduce(group, True)))
        for scope, block in scopes:
            results.append(dict(band=band, profile=profile, scope=scope, **_stats(block, draws)))
    return pd.DataFrame(results)


def main() -> None:
    """Require the independently timed and traced implementations to agree in their inputs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native", required=True)
    p.add_argument("--runs", required=True, nargs="+")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if (len(set(args.runs)) != len(args.runs)
            or not all(re.fullmatch("[a-zA-Z0-9_-]+", v) for v in [args.native, *args.runs, args.out])):
        p.error("Use distinct runs and a fresh output directory")
    gap, cfg = audit._evaluate(args.native, args.runs)
    raw, header = trace._read(args.native)
    controls = _causal(trace._paired(raw, header["args"]))
    times = _wall(pd.concat([scale._read(run)[0] for run in args.runs], ignore_index=True))
    tables = _join(controls, times)
    summary = _summaries(tables, 20000)
    dst = scale.RESULTS / args.out
    dst.mkdir(exist_ok=False)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    for tag, df in (("audit", gap), ("tables", tables), ("times", times), ("summary", summary)):
        df.to_csv(dst / f"{tag}.csv", index=False, mode="x")
    print(f"Verified {len(gap)} ordered K signatures and {len(tables)} table x budget rows in {dst}")
    print(summary[["scope", "band", "profile", "units", "d_auc", "d_logloss", "speed_full", "worst"]].to_string())


if __name__ == "__main__":
    main()
