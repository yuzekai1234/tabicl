"""Pool independent support-seed studies after rechecking paired anchors and folds.

    python scripts/summarize_selective_path.py --runs st141_path st141_extra --out st148_path \
        --selector floor --method both --vs subset input output wronginput wrongoutput wrongboth \
        shallowboth shallowplain shallowN fullboth fullplain notree noreplay

Requires the paired scores and checked layer ledgers from study_selective_fair.
First average folds and independent trials within each dataset. The 95%
percentile intervals resample datasets. Trial SD, computed over table means
by trial, separately describes support variation on these particular tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re

import numpy as np
import pandas as pd

from study_selective import RESULTS


# ---- Reconstruct the pairing instead of averaging pre-aggregated summaries
ID = ["dataset", "split", "profile", "trial", "strategy"]
METRICS = ["auc", "logloss", "acc", "brier", "ece"]
EXTRA = ["layers", "updates", "summaries", "query_updates", "calibration_updates", "state_ratio", "total_pairs"]


def _restore_probe_free_identity(costs: pd.DataFrame, run: str, selector: str) -> pd.DataFrame:
    """Recover and verify the empty probe fold in older support-only ledgers."""
    if not re.fullmatch("st[0-9]+[a-zA-Z0-9_]*", run):
        raise ValueError("Expected a named probe-free study")
    raw = RESULTS / ("a" + run[2:])
    traces = [
        row
        for path in sorted(raw.glob("trace_*.jsonl"))
        for line in path.read_text().splitlines()
        if (row := json.loads(line))["strategy"].startswith(selector + "_")
    ]
    digest = hashlib.sha256(b"").hexdigest()
    if not traces or any(row["probes"] != 0 or row["fold"] != digest for row in traces):
        raise ValueError("Missing or nonempty calibration fold")
    if (costs.calibration_updates != 0).any():
        raise ValueError("Unexpected calibration updates")
    key = [*ID, "indices"]
    verify = pd.DataFrame(traces)
    joined = costs.merge(verify[key + ["fold"]], how="outer", on=key, indicator=True, validate="one_to_one")
    if not joined._merge.eq("both").all():
        raise ValueError("Missing or conflicting raw support identity")
    return joined.drop(columns="_merge")


def _pairs(run: str, selector: str) -> pd.DataFrame:
    root = RESULTS / run
    scores = pd.read_csv(root / "pairs.csv")
    costs = pd.read_csv(root / "costs.csv")
    a = scores[scores.strategy.str.startswith(selector + "_")]
    b = costs[costs.selector == selector]
    if "fold" not in b:
        b = _restore_probe_free_identity(b, run, selector)
    keys = ID + ["n", "q", "k"]
    data = a.merge(b[keys + ["indices", "fold", *EXTRA]], how="outer", on=keys, indicator=True,
                   validate="one_to_one")
    if data.empty or not (data._merge == "both").all() or data[["indices", "fold"]].isna().any().any():
        raise ValueError("Scores and layer traces do not pair")
    data["strategy"] = data.strategy.str.slice(len(selector) + 1)
    data["source"] = run
    return data


def _check(data: pd.DataFrame) -> None:
    """Validate the complete dataset x trial x profile x method product."""
    if data.duplicated(ID).any() or not np.isfinite(data[METRICS + EXTRA + ["d_" + m for m in METRICS]]).all().all():
        raise ValueError("Repeated or nonfinite rows")
    keys = data[["dataset", "split"]].drop_duplicates()
    for col in ["profile", "trial", "strategy"]:
        keys = keys.merge(data[[col]].drop_duplicates(), how="cross")
    if len(keys) != len(data):
        raise ValueError("Missing cells across methods, folds and support trials")
    groups = data.groupby(ID[:-1])
    if (groups[["indices", "fold"]].nunique() != 1).any().any():
        raise ValueError("Mixed K or P row identities")
    for metric in METRICS:
        factor = 100 if metric in ("auc", "acc") else 1.
        ref = data[metric] - data["d_" + metric] / factor
        dense = ref.groupby([data.dataset, data.split])
        if (dense.max() - dense.min()).max() > 1e-6:
            raise ValueError("Mismatched full baseline for " + metric)


def _contrasts(data: pd.DataFrame, method: str, vs: list[str]) -> pd.DataFrame:
    key = ID[:-1]
    focus = data[data.strategy == method]
    results = []
    for control in ["dense", *vs]:
        merged = focus[key + METRICS + EXTRA + ["k", "n", "q"]].copy()
        if control != "dense":
            other = data[data.strategy == control][key + METRICS]
            merged = merged.merge(other, on=key, suffixes=("", "_control"), validate="one_to_one")
        if len(merged) != len(focus) or not len(merged):
            raise ValueError(f"Missing paired methods {method} or {control}")
        for metric in METRICS:
            col = "d_" + metric
            if control == "dense":
                merged[col] = focus[col].to_numpy()
            else:
                factor = 100 if metric in ("auc", "acc") else 1.
                merged[col] = factor * (merged[metric] - merged.pop(metric + "_control"))
        results.append(merged.assign(strategy=method, reference=control))
    return pd.concat(results, ignore_index=True)


# ---- Paired task intervals, trial sensitivity, and full tables
def _summarize(args: argparse.Namespace) -> None:
    data = pd.concat([_pairs(run, args.selector) for run in args.runs], ignore_index=True)
    _check(data)
    pairs = _contrasts(data, args.method, args.vs)
    group = ["profile", "strategy", "reference"]
    trials = pairs.drop(columns="split").groupby(group + ["dataset", "trial"], as_index=False).mean(numeric_only=True)
    tables = trials.drop(columns="trial").groupby(group + ["dataset"], as_index=False).mean(numeric_only=True)
    seeds = trials.groupby(group + ["trial"], as_index=False).mean(numeric_only=True)
    n = tables.dataset.nunique()
    draws = np.random.default_rng(4701).integers(n, size=(20000, n))
    rows = []
    for key, part in tables.groupby(group):
        part = part.sort_values("dataset")
        fixed = seeds[(seeds.profile == key[0]) & (seeds.reference == key[2])]
        row = dict(zip(group, key)) | part.mean(numeric_only=True).to_dict()
        row.update(tables=n, trials=len(fixed), wins=int((part.d_auc > 0.).sum()),
                   median=part.d_auc.median(), worst=part.loc[part.d_auc.idxmin(), "dataset"],
                   worst_pp=part.d_auc.min(), losses_02=int((part.d_auc < -.2).sum()),
                   losses_05=int((part.d_auc < -.5).sum()))
        for col in ("d_auc", "d_logloss"):
            samples = part[col].to_numpy()[draws].mean(1)
            row[col + "_lo"], row[col + "_hi"] = np.percentile(samples, [2.5, 97.5])
            row[col + "_sd"] = fixed[col].std()
            row[col + "_worst_seed"] = fixed[col].min() if col == "d_auc" else fixed[col].max()
        rows.append(row)
    dest = RESULTS / args.out
    dest.mkdir(exist_ok=False)
    (dest / "config.json").write_text(json.dumps(vars(args), indent=2))
    for name, frame in (("summary", pd.DataFrame(rows)), ("tables", tables), ("seeds", seeds), ("pairs", pairs)):
        frame.to_csv(dest / (name + ".csv"), mode="x", index=False)
    print("Validated", len(data), "aligned rows across", n, "tables and", data.trial.nunique(), "distinct trials")


def main() -> None:
    """Reject duplicate trials, bad pairing and mixed baseline predictions."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--selector", default="floor")
    p.add_argument("--method", required=True)
    p.add_argument("--vs", nargs="+", required=True)
    args = p.parse_args()
    if (not all(re.fullmatch("[A-Za-z0-9_-]+", s) for s in [*args.runs, args.out, args.method, args.selector, *args.vs])
            or len(set([*args.vs, args.method, "dense"])) != len(args.vs) + 2):
        p.error("Invalid or repeated comparison names")
    _summarize(args)


if __name__ == "__main__":
    main()
