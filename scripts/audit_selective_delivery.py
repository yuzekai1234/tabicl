"""Cross-check measured single-context runs and compare like-for-like latency.

    python scripts/audit_selective_delivery.py --name a263_dev --out access_266_dev \
        --traces a220_trace a259_dev a261_dev a264_dev

Only the first draw participates in time matches. The complete set of
baselines is evaluated before any matching; scores do not enter selection.
An example with no qualifying control remains in the coverage denominator.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

import _selective_delivery as study
import measure_selective_delivery as measured
import study_selective_native as native


# ---- Match each original validation sample, independent of scores
KEYS = study.COMMON
GROUP = ["band", "point", "rule"]
TABLE = ["suite", "dataset", "family", "strict_source"]
LIMIT = np.log(1.10) + 1.e-12


def _candidates(obs: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows = []
    for _, group in obs[obs.trial.eq(seed)].groupby(KEYS):
        plain = group.point.str.fullmatch("p[0-9]+")
        controls = group[plain | group.point.eq("full")].sort_values(["slots", "point"])
        if not len(controls) or not np.isfinite(controls.cold_ms).all() or (controls.cold_ms <= 0).any():
            raise ValueError("No eligible latency measurements")
        for row in group[~plain & ~group.point.isin(study.ORIGINAL)].itertuples():
            dist = np.log(controls.cold_ms / row.cold_ms)
            if not np.isfinite(dist).all():
                raise ValueError("Expected positive finite elapsed time")
            near = dist.abs().idxmin()
            under = controls[dist <= 0.]
            closest = near if abs(dist.at[near]) <= LIMIT else None
            # The strict budget rule uses the largest support count within budget.
            # It can prefer a faster operating point, even if the next point is closer.
            within = under.index[-1] if len(under) else None
            exact = controls.index[controls.slots.eq(row.slots)]
            for rule, at in (("same_k", exact[0] if len(exact) else None), ("near", closest),
                             ("no_slower", within), ("closest", near)):
                result = {k: getattr(row, k) for k in measured.BASE + ["point", "trial", "slots", "cold_ms"]}
                result.update(rule=rule, matched=int(at is not None), band="long" if row.n >= 16384 else "medium")
                if at is not None:
                    ref = controls.loc[at]
                    result.update(
                        control=ref.point, fraction=ref.slots / ref.n, log_speed=dist.at[at],
                        d_auc=100. * (row.auc - ref.auc), d_logloss=row.logloss - ref.logloss,
                        d_acc=100. * (row.acc - ref.acc), d_brier=row.brier - ref.brier,
                        d_ece=row.ece - ref.ece,
                    )
                rows.append(result)
    df = pd.DataFrame(rows)
    if not len(df) or df.duplicated(KEYS + ["point", "rule"]).any():
        raise ValueError("No valid time comparisons")
    return df


def _tables(pairs: pd.DataFrame) -> pd.DataFrame:
    cols = ["fraction", "log_speed", "d_auc", "d_logloss", "d_acc", "d_brier", "d_ece", "cold_ms"]
    grouped = pairs.groupby(TABLE + GROUP)
    out = grouped[cols].mean().join(grouped.matched.agg(["sum", "size"])).reset_index()
    out = out.rename(columns={"sum": "matched", "size": "total"})
    out["complete"] = out.matched.eq(out.total)
    return out


def _summary(tables: pd.DataFrame, samples: int = 20000) -> pd.DataFrame:
    rows = []
    for key, block in tables.groupby(GROUP):
        regular = list(block.groupby("suite"))
        if {"talent", "tabarena"}.issubset(set(block.suite)):
            regular.append(("strict_source", block[block.strict_source]))
        for name, part in regular:
            collapse = name == "strict_source"
            unit = "family" if collapse else "dataset"
            groups = part.groupby(unit)
            avg = groups.mean(numeric_only=True)
            complete = avg[groups.complete.all()]
            row = dict(zip(GROUP, key))
            row.update(scope=name, eligible=len(avg), units=len(complete), splits=int(part.total.sum()),
                       matched_splits=int(part.matched.sum()), tables=len(part), matched_tables=int(part.complete.sum()))
            if len(complete):
                d = complete.d_auc
                row.update(wins=int((d > 0).sum()), median=float(d.median()), worst=float(d.min()),
                           worst_name=d.idxmin(), lost_02=int((d < -.2).sum()), lost_05=int((d < -.5).sum()),
                           speed=float(np.exp(complete.log_speed.mean())), fraction=float(complete.fraction.mean()))
                rng = np.random.default_rng(265017)
                idx = rng.integers(len(d), size=(samples, len(d)))
                for label in ["d_auc", "d_logloss", "d_acc", "d_brier", "d_ece"]:
                    v = complete[label].to_numpy()
                    row[label] = v.mean()
                    if len(d) > 1 and label in ("d_auc", "d_logloss"):
                        row[label + "_lo"], row[label + "_hi"] = np.quantile(v[idx].mean(1), [.025, .975])
            rows.append(row)
    return pd.DataFrame(rows)


# ---- Independently evaluated control against the intervention grid
def _crosscheck(raw: pd.DataFrame, source: pd.DataFrame, seed: int = 17) -> pd.DataFrame:
    target = raw[raw.trial.eq(seed) & raw.rep.ge(0)].copy()
    shape = KEYS + ["n", "d", "q", "point"]
    lookup = source[source.trial.eq(seed) & source.profile.eq("1/4")].copy()
    if not len(lookup):
        raise ValueError("No compatible source observations")
    lookup["point"] = lookup.strategy.str.removeprefix("sample_") + "25"
    lookup.loc[lookup.point.eq("fullblend25"), "point"] = "fullblend"
    lookup = lookup[lookup.point.isin(set(target.point))]
    if set(lookup.point).isdisjoint({"dual25", "only25", "late25", "bareresolution25", "bareunionresolve25"}):
        raise ValueError("Missing common support control")
    full = source[source.strategy.eq("dense")].assign(point="full")
    lookup = pd.concat([lookup, full])
    if lookup.duplicated(shape).any():
        raise ValueError("Non-unique source identifiers")
    # A long-only follow-up may use a subset of a complete medium+long grid.
    lookup = lookup[lookup.row_key.isin(set(target.row_key))]
    fields = [*shape, "active_sha", "auc", "logloss"]
    shared = target[target.point.isin(set(lookup.point))]
    merged = shared.merge(lookup[fields], on=shape, how="outer", validate="many_to_one",
                          suffixes=("", "_base"), indicator=True)
    demand = merged.point.ne("full")
    if (not merged._merge.eq("both").all() or len(merged) != len(shared)
            or set(merged.row_key) != set(target.row_key)
            or merged.loc[demand, "assigned"].ne(merged.loc[demand, "active_sha"]).any()):
        raise ValueError("Different row selection or table coverage")
    for score in ("auc", "logloss"):
        merged["gap_" + score] = (merged[score] - merged[score + "_base"]).abs()
        if not np.isfinite(merged["gap_" + score]).all():
            raise ValueError("Missing source metric")
    return merged[[*shape, "rep", "gap_auc", "gap_logloss"]]


def main() -> None:
    """Report exact support and deployment contrasts with coverage denominators."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--traces", nargs="*", default=[])
    args = p.parse_args()
    if not all(re.fullmatch("[A-Za-z0-9_-]+", n) for n in [args.name, args.out, *args.traces]):
        p.error("Invalid run name")
    raw, cfg = measured._load(args.name)
    obs = measured._collapse(raw, cfg.seeds[0])
    pairs = _candidates(obs, cfg.seeds[0])
    near = measured._matched(obs, cfg.seeds[0])
    old = near.set_index(KEYS + ["point"]).sort_index()
    new = pairs[pairs.rule.eq("near")].set_index(KEYS + ["point"]).sort_index()
    for col in ["matched", "control", "d_auc", "d_logloss"]:
        pd.testing.assert_series_equal(old.reindex(columns=[col])[col], new[col], check_dtype=False)
    tables = _tables(pairs)
    summary = _summary(tables)
    outputs = dict(summary=summary, tables=tables, pairs=pairs)
    if args.traces:
        audits = []
        for trace in args.traces:
            source, _ = native._read(trace)
            audits.append(_crosscheck(raw, source, cfg.seeds[0]).assign(trace=trace))
        checks = pd.concat(audits, ignore_index=True)
        outputs["audit"] = checks
        gap = checks.groupby(["trace", "point"])[["gap_auc", "gap_logloss"]].max()
        outputs["gaps"] = gap.reset_index()
        print("Absolute differences, including independent GPU arithmetic", gap.max().to_dict())
    root = native.RUNS / args.out
    root.mkdir(exist_ok=False)
    for tag, frame in outputs.items():
        frame.to_csv(root / f"{tag}.csv", index=False, mode="x")
    print("Verified", len(pairs), "draw-matched comparisons")


if __name__ == "__main__":
    main()
