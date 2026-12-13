"""Conditional tail risk of one deployed draw and sensitivity to one influential table.

A800, from the experiment root:
    python scripts/audit_selective_tail.py --name a286_uci --out tail_287
    python scripts/audit_selective_tail.py --name a286_again --out tail_287_followup

Use all observations. Average over seeds, folds and datasets in that order.
The fraction of individual draws crossing a threshold is a different
statistic from the fraction of mean table effects crossing that threshold.
Neither statistic selects a model. All speed estimates use the first draw.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

import measure_selective_delivery as measured
import study_selective_native as native


# ---- Pair before averaging. Never pool a large set of query rows across tasks.
BY = ["band", "point", "reference"]
TABLE = ["suite", "dataset", "strict_source", "family", *BY]
METRICS = ["d_auc", "d_logloss", "log_speed_cold_ms", "hurt02", "hurt05", "improved", "both", "paid"]
SPLIT_METRICS = ["all_hurt02", "all_hurt05", "swing", "low", "high"]


def _tables(pairs: pd.DataFrame, seeds: list[int]) -> pd.DataFrame:
    keys = TABLE + ["split"]
    if (len(seeds) != len(set(seeds)) or not len(pairs)
            or pairs.duplicated(keys + ["trial"]).any() or set(pairs.trial) != set(seeds)
            or not np.isfinite(pairs[["d_auc", "d_logloss", "log_speed_cold_ms"]]).all().all()
            or pairs.groupby(keys).size().ne(len(seeds)).any()):
        raise ValueError("Expected one valid entry per seed and fold")
    if pairs.groupby(keys).log_speed_cold_ms.nunique().ne(1).any():
        raise ValueError("Latency must be paired using the first draw")
    p = pairs.assign(
        hurt02=pairs.d_auc < -.2, hurt05=pairs.d_auc < -.5, improved=pairs.d_auc > 0,
        both=(pairs.d_auc > 0) & (pairs.d_logloss < 0),
        paid=(pairs.d_auc < 0) & (pairs.log_speed_cold_ms < 0),
    )
    by_split = p.groupby(keys)
    split = by_split[METRICS].mean()
    split["all_hurt02"] = by_split.hurt02.all()
    split["all_hurt05"] = by_split.hurt05.all()
    split["swing"] = by_split.d_auc.max() - by_split.d_auc.min()
    split["low"] = by_split.d_auc.min()
    split["high"] = by_split.d_auc.max()
    table = split.groupby(TABLE)
    return table[METRICS + SPLIT_METRICS].mean().join(table.size().rename("splits")).reset_index()


def _summarize(tables: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, frame in tables.groupby(BY):
        groups = list(frame.groupby("suite"))
        if {"tabarena", "talent"}.issubset(set(frame.suite)):
            families = frame[frame.strict_source].groupby("family", as_index=False).mean(numeric_only=True)
            if len(families):
                groups.append(("strict_source", families.assign(dataset=families.family)))
        for scope, group in groups:
            ordered = group.sort_values(["d_auc", "dataset"])
            worst_ll = group.sort_values(["d_logloss", "dataset"]).iloc[-1]
            no_best = ordered.iloc[:-1]
            no_worst = ordered.iloc[1:]
            stats = group[METRICS + SPLIT_METRICS].mean().to_dict()
            rows.append(dict(
                scope=scope, **dict(zip(BY, key)), units=len(group), **stats,
                speed=np.exp(stats["log_speed_cold_ms"]), drop_best=ordered.iloc[-1].dataset,
                d_auc_drop_best=no_best.d_auc.mean(), d_logloss_drop_best=no_best.d_logloss.mean(),
                drop_worst=ordered.iloc[0].dataset, d_auc_drop_worst=no_worst.d_auc.mean(),
                d_logloss_drop_worst=no_worst.d_logloss.mean(),
                max_ll=worst_ll.d_logloss, max_ll_dataset=worst_ll.dataset,
                median_ll=group.d_logloss.median(), wins_ll=int((group.d_logloss < 0).sum()),
                better_both=int(((group.d_auc > 0) & (group.d_logloss < 0)).sum()),
                slower_worse=int(((group.d_auc < 0) & (group.log_speed_cold_ms < 0)).sum()),
            ))
    return pd.DataFrame(rows)


# ---- Audit the compact, single-draw export and cumulative work
def _export(obs: pd.DataFrame) -> pd.DataFrame:
    keys = ["suite", "dataset", "split", "trial", "point"]
    if (obs.duplicated(keys).any() or (obs.slots > obs.n).any() or (obs.slots < 1).any()
            or not np.isfinite(obs[["n", "q", "slots", "auc", "logloss", "cold_ms"]]).all().all()):
        raise ValueError("Invalid deployment record")
    k = obs.slots.astype("int64")
    out = obs[keys + ["n", "q", "d", "c", "slots", "auc", "logloss", "acc", "brier", "ece"]].copy()
    out["support_states"] = 12 * k
    out["query_states"] = 12 * obs.q
    out["support_pairs"] = 12 * k * k
    out["query_pairs"] = 12 * k * obs.q
    for col in ("cold_ms", "fit_ms", "predict_ms", "peak_mib"):
        out[col] = obs[col].where(obs.trial == 17)
    return out.sort_values(keys)


def main() -> None:
    """Write deployment-draw metrics, table means and tail diagnostics."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not all(re.fullmatch("[A-Za-z0-9_-]+", n) for n in (args.name, args.out)):
        p.error("Invalid name")
    raw, cfg = measured._load(args.name)
    obs = measured._collapse(raw, cfg.seeds[0])
    pairs = measured._pairs(obs, cfg)
    pairs["band"] = np.where(pairs.n >= 16384, "long", "medium")
    tables = _tables(pairs, cfg.seeds)
    summary = _summarize(tables)
    draws = _export(obs)
    dest = native.RUNS / args.out
    dest.mkdir(exist_ok=False)
    for name, data in (("summary", summary), ("tables", tables), ("draws", draws)):
        data.to_csv(dest / f"{name}.csv", mode="x", index=False)
    print("Verified", len(draws), "draws and", len(tables), "paired table effects")


if __name__ == "__main__":
    main()
