"""Report latency-matched quality comparisons for the real classifier grid.

Run on A800 from the checkout after benchmark_selective_frontier.py --points:
    python scripts/summarize_selective_time.py --run a49_time --out matched_49

The matching algorithm sees only time and fixed model budgets. It never
consults evaluation scores. Keep unmatched requests in the detail CSV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


# ---- Raw observations
ROOT = Path("/data/yzk/tabicl")
RESULTS = ROOT / "results/selective"
LOGS = ROOT / "logs/selective"
MEASURES = ["cold_ms", "repeat_ms", "fit_ms", "predict_ms", "peak_mib", "cache_mib", "auc", "logloss", "acc"]
SHAPE = ["dataset", "split", "n", "d", "q"]
POLICY = ["point", "method", "k", "views", "actual_views"]


def _validate(df: pd.DataFrame, points: list[str], reps: int) -> pd.DataFrame:
    """Reduce repetitions to medians after checking every requested measurement."""
    if (df.empty or df.error.fillna("").ne("").any() or df[SHAPE + POLICY].isna().any().any()
            or not np.isfinite(df[MEASURES].to_numpy()).all() or (df[["cold_ms", "repeat_ms"]] <= 0).any().any()):
        raise ValueError("Found invalid timing or quality observations")
    keys = list(zip(df.point, df.rep))
    requested = {(p, r) for p in points for r in range(reps)}
    if set(keys) != requested or len(keys) != len(requested) or len(df[SHAPE].drop_duplicates()) != 1:
        raise ValueError("Repeated or missing point, repetition or dataset")
    for row in df.itertuples():
        if (row.point != f"{row.method}/{row.views}/{row.k}" or not 1 <= row.actual_views <= row.views
                or not 0 <= row.k < row.n):
            raise ValueError("Operating point does not match the executed configuration")
    policy = list(POLICY)
    if "support_slots" in df:
        expected = np.where(df.k == 0, df.n, df.k) * df.contexts
        if not (df.support_slots == expected).all():
            raise ValueError("Incorrect number of support slots")
        policy += ["support_slots", "contexts"]
    groups = df.groupby(SHAPE + policy, sort=True, as_index=False)
    out = groups[MEASURES].median()
    if len(out) != len(points):
        raise ValueError("Mismatch across repetitions")
    if "support_slots" in out:
        out["deep_rows"] = out.support_slots
    else:
        out["deep_rows"] = np.where(out.k == 0, out.n, out.k) * out.actual_views
    return out


def _read(name: str) -> pd.DataFrame:
    """Read one completed queue of independent per-table measurements."""
    logdir = LOGS / name
    if (logdir / "exit_code").read_text().strip() != "0":
        raise ValueError("An incomplete benchmark may not be used")
    args = json.loads((logdir / "grid.json").read_text())["args"]
    items = []
    for mode in args["modes"]:
        root = RESULTS / f"{name}_{mode}_grid"
        paths = sorted(root.glob("real_*.csv"))
        if len(paths) != 8:
            raise ValueError(f"Missing benchmark shards: {root}")
        for path in paths:
            cfg = json.loads(path.with_suffix(".json").read_text())["args"]
            if (cfg["points"] != args["points"] or cfg["repeats"] != args["repeats"]
                    or any(cfg[c] != args[c] for c in ("sample_seed", "max_test", "max_train", "pool_metric"))):
                raise ValueError(f"Inconsistent arguments: {path}")
            out = _validate(pd.read_csv(path), args["points"], args["repeats"])
            items.append(out.assign(precision=mode, shard=cfg["shard"]))
    df = pd.concat(items, ignore_index=True)
    if df.duplicated(["precision", "dataset", "point"]).any() or len(df[SHAPE].drop_duplicates()) != 8:
        raise ValueError("Duplicate datasets or unmatched samples across precision modes")
    return df


# ---- Matching, independent of scores
def _under(table: pd.DataFrame, metric: str, ceiling: float, order: list[str]) -> pd.Series | None:
    """Pick the largest affordable budget, then the faster point if budgets are tied."""
    ok = table.loc[table[metric] <= ceiling]
    if ok.empty:
        return None
    return ok.sort_values(order + [metric, "point"], ascending=[False] * len(order) + [True, True]).iloc[0]


def _nearest(table: pd.DataFrame, metric: str, target: float) -> pd.Series | None:
    """Use a symmetric factor of 1.1, independent of which side is the reference."""
    if table.empty:
        return None
    factor = np.maximum(table[metric] / target, target / table[metric])
    if factor.min() > 1.1:
        return None
    return table.loc[factor.idxmin()]


def _detail(
    key: tuple[str, str, str, str, str],
    ref: pd.Series | None,
    candidate: pd.Series | None,
) -> dict:
    mode, dataset, metric, comparison, request = key
    row = dict(precision=mode, dataset=dataset, metric=metric, comparison=comparison, request=request)
    for entry, role in ((ref, "reference"), (candidate, "candidate")):
        if entry is not None:
            for c in ("point", "deep_rows", "actual_views", "auc", "logloss", "acc", "peak_mib", "cache_mib"):
                row[f"{role}_{c}"] = entry[c]
            row[f"{role}_ms"] = entry[metric]
    valid = ref is not None and candidate is not None
    row["matched"] = valid
    if valid:
        row.update(speed=ref[metric] / candidate[metric], d_auc=100 * (candidate.auc - ref.auc),
                   d_logloss=candidate.logloss - ref.logloss, d_acc=100 * (candidate.acc - ref.acc),
                   deep_ratio=candidate.deep_rows / ref.deep_rows)
    return row


def _match(df: pd.DataFrame) -> pd.DataFrame:
    """Use dense or KV controls for cold and repeated predictions, respectively."""
    rows = []
    for (mode, dataset), table in df.groupby(["precision", "dataset"], sort=True):
        for metric, base, choices in (
            ("cold_ms", "dense", ("compact", "reader", "regions")),
            ("repeat_ms", "kv", ("compact_cache", "reader_cache", "regions_cache")),
        ):
            choices += tuple(m for m in sorted(table.method.unique()) if re.match(r"p[0-9]+_", m)
                             and m.endswith("_cache") == (metric == "repeat_ms"))
            dense = table[table.method == base]
            selected = table[table.method.isin(choices)]
            if not len(selected):
                continue
            full = dense[dense.views == 4]
            if len(full) != 1:
                raise ValueError("Each device must have a matched four-view reference")
            for _, candidate in pd.concat((selected, dense)).iterrows():
                key = (mode, dataset, metric)
                point = candidate.point
                rows.append(_detail((*key, "four_views", point), full.iloc[0], candidate))
                single = dense[dense.views == 1]
                if len(single):
                    rows.append(_detail((*key, "one_view", point), single.iloc[0], candidate))
                if candidate.method == base:
                    continue
                ref = _under(dense, metric, candidate[metric], ["actual_views", "views"])
                rows.append(_detail((*key, "affordable_dense", point), ref, candidate))
                near = _nearest(dense, metric, candidate[metric])
                rows.append(_detail((*key, "within_10pct", point), near, candidate))
            for _, ref in dense[dense.views.isin([1, 2, 4])].iterrows():
                for method in choices:
                    views = 1 if re.match(r"p[0-9]+_", method) else 4
                    group = selected[(selected.method == method) & (selected.views == views)]
                    if not len(group):
                        continue
                    candidate = _under(group, metric, ref[metric], ["k"])
                    request = f"{method}/{views}/at_{base}_{ref.views}"
                    rows.append(_detail((mode, dataset, metric, "affordable_k", request), ref, candidate))
    return pd.DataFrame(rows)


# ---- Paired dataset-level uncertainty
def _summarize(pairs: pd.DataFrame, draws: int) -> pd.DataFrame:
    rows = []
    for key, group in pairs.groupby(["precision", "metric", "comparison", "request"], sort=True):
        ok = group[group.matched].sort_values("dataset")
        row = dict(precision=key[0], metric=key[1], comparison=key[2], request=key[3],
                   matched=len(ok), total=len(group), unmatched="|".join(group[~group.matched].dataset))
        if len(ok):
            sample = np.random.default_rng(20261212).integers(0, len(ok), (draws, len(ok)))
            for c in ("speed", "d_auc", "d_logloss", "d_acc", "deep_ratio"):
                values = ok[c].to_numpy()
                if c == "speed":
                    values = np.log(values)
                stats = np.r_[values.mean(), np.quantile(values[sample].mean(1), [0.025, 0.975])]
                if c == "speed":
                    stats = np.exp(stats)
                row[c], row[c + "_lo"], row[c + "_hi"] = stats
            row.update(auc_worse_1pp=int((ok.d_auc < -1).sum()), auc_worst=ok.d_auc.min(),
                       slower=int((ok.speed < 1).sum()), peak_mib=ok.candidate_peak_mib.max(),
                       cache_mib=ok.candidate_cache_mib.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Write raw medians, every pairing and the equal-table summary to a new directory."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--draws", type=int, default=10000)
    args = p.parse_args()
    if args.draws < 1000 or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in (args.out, args.run)):
        p.error("Invalid result name or bootstrap size")
    df = _read(args.run)
    pairs = _match(df)
    summary = _summarize(pairs, args.draws)
    dest = RESULTS / args.out
    dest.mkdir(exist_ok=False)
    for target, values in (("medians", df), ("pairs", pairs), ("summary", summary)):
        values.to_csv(dest / f"{target}.csv", index=False, mode="x")
    print(f"Saved {len(pairs)} pairs and {len(summary)} summaries to {dest}")


if __name__ == "__main__":
    main()
