"""Paired comparisons of selective ICL runs, bootstrapping whole datasets.

On A800, run for example:
    python scripts/summarize_selective.py --name paired01 --ref a01_fp32_dev \
        --runs a01_fp32_dev a07_transport a12_blend_pilot_dev --suite val

All candidates are compared to the requested reference method and checkpoint.
Each table contributes one observation after averaging its matched splits.
A nonzero failure count or missing tasks require explicit --allow_partial.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_selective import RESULTS
from _selective_splits import SUITES


# ---- Integrity checks
KEY = ["dataset", "split"]
DESIGN = ["n_train", "n_test", "n_feat", "n_class", "views"]
MEASURES = ["auc", "logloss", "acc"]
PAIRED = ["suite", "seed", "n_estimators", "max_train", "max_test", "amp"]


def _read(name: str, suite: str) -> tuple[pd.DataFrame, dict, int]:
    """Reject accidental changes to splits, model selection or execution parameters across shards."""
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"Unsafe results name: {name}")
    root = RESULTS / name
    specs = [json.loads(path.read_text()) for path in sorted(root.glob(f"{suite}_*.json"))]
    if not specs or sorted(s["args"]["shard"] for s in specs) != list(range(specs[0]["args"]["shards"])):
        raise ValueError(f"Incomplete run definition for {name}")
    args = specs[0]["args"].copy()
    for spec in specs:
        local = spec["args"].copy()
        local["shard"] = args["shard"]
        if local != args or spec["sha256"] != specs[0]["sha256"]:
            raise ValueError(f"Configuration or input drift across {name} shards")
    data = pd.concat([pd.read_csv(path, dtype={"split": str, "dataset": str})
                      for path in sorted(root.glob(f"{suite}_*.csv"))], ignore_index=True)
    if data.duplicated([*KEY, "method", "k"]).any():
        raise ValueError(f"Repeated splits for {name}")
    failed = data.error.notna()
    return data.loc[~failed].copy(), args, int(failed.sum())


def _resample(values: pd.Series, draws: int) -> tuple[float, float, float]:
    """Point estimate and percentile interval over datasets, in the supplied units."""
    vals = values.dropna().to_numpy()
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(5513)
    simulated = rng.choice(vals, size=(draws, len(vals)), replace=True).mean(axis=1)
    lo, hi = np.quantile(simulated, [0.025, 0.975])
    return float(np.mean(vals)), float(lo), float(hi)


def _compare(
    reference: pd.DataFrame, candidate: pd.DataFrame, run: str, method: str, k: int, args: argparse.Namespace
) -> tuple[dict, pd.DataFrame]:
    paired = reference.merge(candidate, on=KEY, how="outer", validate="one_to_one",
                             indicator=True, suffixes=("_ref", ""))
    nonmatches = int((paired["_merge"] != "both").sum())
    if nonmatches and not args.allow_partial:
        raise ValueError(f"{run}/{method}/{k}: {nonmatches} unmatched splits")
    paired = paired.loc[paired["_merge"] == "both"].copy()
    for column in DESIGN:
        if not (paired[column] == paired[f"{column}_ref"]).all():
            raise ValueError(f"{run}/{method}/{k}: mismatch in {column}")
    if args.longer_than_k:
        paired = paired[paired.n_train > k].copy()
    if not len(paired):
        raise ValueError(f"{run}/{method}/{k}: no matched tasks")
    for metric in MEASURES:
        factor = 1 if metric == "logloss" else 100
        paired["d_" + metric] = factor * (paired[metric] - paired[f"{metric}_ref"])
    columns = [*DESIGN, *MEASURES, *["d_" + c for c in MEASURES]]
    tables = paired.groupby("dataset", sort=True)[columns].mean()
    tables["splits"] = paired.groupby("dataset").size()
    tables = tables.assign(run=run, method=method, k=int(k))
    summary = dict(run=run, method=method, k=int(k), matched=len(paired), unmatched=nonmatches,
                   datasets=len(tables), with_auc=tables.d_auc.count(), auc=tables.auc.mean(),
                   logloss=tables.logloss.mean(), acc=tables.acc.mean(),
                   loss_1pp=int((tables.d_auc < -1).sum()), loss_5pp=int((tables.d_auc < -5).sum()),
                   worst_pp=tables.d_auc.min(),
                   worst=tables.d_auc.idxmin() if tables.d_auc.notna().any() else None)
    for metric in MEASURES:
        col = f"d_{metric}"
        summary[col], summary[col + "_lo"], summary[col + "_hi"] = _resample(tables[col], args.draws)
    return summary, tables.reset_index()


# ---- Command line
def main() -> None:
    """Write summary and per-table data using exclusive output paths."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--suite", choices=SUITES, default="val")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--ref", required=True, help="Run containing the reference predictions")
    p.add_argument("--reference_method", default="full")
    p.add_argument("--reference_k", type=int, default=0)
    p.add_argument("--draws", type=int, default=10000)
    p.add_argument("--allow_partial", action="store_true")
    p.add_argument("--longer_than_k", action="store_true")
    args = p.parse_args()
    if not args.name or Path(args.name).name != args.name or args.name in (".", "..") or args.draws < 100:
        p.error("Invalid output name or bootstrap budget")
    df, config, failures = _read(args.ref, args.suite)
    reference = df[(df.method == args.reference_method) & (df.k == args.reference_k)]
    if reference.empty or (failures and not args.allow_partial):
        raise ValueError("Missing or incomplete reference")
    summaries, details = [], []
    for run in args.runs:
        df, cfg, failed = _read(run, args.suite)
        for field in PAIRED:
            if cfg[field] != config[field]:
                raise ValueError(f"{run}: cannot pair different {field}")
        if failed and not args.allow_partial:
            raise ValueError(f"{run}: {failed} failed records")
        for (method, k), group in df.groupby(["method", "k"]):
            row, table = _compare(reference, group, run, method, k, args)
            summaries.append(dict(**row, run_failures=failed, sample_seed=cfg["sample_seed"]))
            details.append(table)
    out = RESULTS / args.name
    out.mkdir(exist_ok=False)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(out / "tables.csv", index=False)
    print(f"Saved {len(summaries)} comparisons in {out}")


if __name__ == "__main__":
    main()
