"""Estimate how often one deployed draw falls outside the mean comparison.

A800, conda tabicl:
    python scripts/report_selective_draws.py --trace a220_trace --out draws_257_dev
    python scripts/report_selective_draws.py --trace a244_trace --out draws_257

These are empirical rates over the five prespecified assignments and all
splits. AUC gaps use percentage points, loss gaps are in natural units.
No assignments are chosen or ensembled. Sample table or source clusters,
not individual rows, folds or draws, for descriptive bootstrap intervals.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

import study_selective_native as native


# ---- Within-split risk first, then table and source averaging
SEEDS = (17, 71, 209, 312, 873)
COMPARE = ("dense", "late", "subset", "fullblend", "shallow", "delta")
SPLIT = ["suite", "family", "strict_source", "dataset", "profile", "reference", "band", "split"]


def _rates(pairs: pd.DataFrame) -> pd.DataFrame:
    frame = pairs[(pairs.point == "dual") & pairs.reference.isin(COMPARE)].copy()
    frame["band"] = np.where(frame.n >= 16384, "long", "medium")
    keys = SPLIT + ["sample_seed"]
    if (not len(frame) or frame.duplicated(keys).any() or set(frame.sample_seed) != set(SEEDS)
            or not frame.groupby(SPLIT).size().eq(len(SEEDS)).all()
            or not frame.groupby(native.MASK).size().eq(len(COMPARE)).all()
            or set(frame.reference) != set(COMPARE)
            or not np.isfinite(frame[["d_auc", "d_logloss"]]).all().all()):
        raise ValueError("Expected all paired controls and five support assignments")
    a = frame.d_auc
    ll = frame.d_logloss
    frame["win"] = a > 0.
    frame["joint_win"] = (a > 0.) & (ll < 0.)
    frame["joint_harm"] = (a < -.2) & (ll > 0.)
    frame["loss_01"] = a < -.1
    frame["loss_02"] = a < -.2
    frame["loss_05"] = a < -.5
    frame["loss_1"] = a < -1.
    frame["excess_02"] = (-.2 - a).clip(lower=0.)
    metrics = [
        "d_auc", "d_logloss", "win", "joint_win", "joint_harm", "loss_01", "loss_02", "loss_05",
        "loss_1", "excess_02",
    ]
    g = frame.groupby(SPLIT)
    out = g[metrics].mean()
    out["seed_sd"] = g.d_auc.std(ddof=1)
    out["worst_draw"] = g.d_auc.min()
    out["best_draw"] = g.d_auc.max()
    out["range"] = out.best_draw - out.worst_draw
    out["all_win"] = out.win.eq(1.)
    out["any_02"] = out.loss_02.gt(0.)
    out["all_02"] = out.loss_02.eq(1.)
    out["hidden_02"] = out.any_02 & out.d_auc.ge(-.2)
    out["all_05"] = out.loss_05.eq(1.)
    out["any_05"] = out.loss_05.gt(0.)
    return out.reset_index()


def _summarize(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = frame.groupby(SPLIT[:-1], as_index=False).mean(numeric_only=True)
    units = []
    for group, data in tables.groupby(["profile", "reference", "band"]):
        scopes = list(data.groupby("suite"))
        if len(scopes) == 2:
            source = data[data.strict_source].groupby("family", as_index=False).mean(numeric_only=True)
            scopes.append(("strict_source", source))
        for scope, part in scopes:
            row = dict(zip(("profile", "reference", "band"), group))
            row.update(scope=scope, units=len(part))
            idx = np.random.default_rng(1789).integers(len(part), size=(20000, len(part)))
            for key in frame.columns:
                if key in SPLIT:
                    continue
                value = part[key].to_numpy(dtype=float)
                row[key] = value.mean()
                if key in ("loss_02", "loss_05", "all_02", "all_05", "win", "joint_harm", "joint_win", "all_win"):
                    row[key + "_lo"], row[key + "_hi"] = np.quantile(value[idx].mean(1), [.025, .975])
            units.append(row)
    return tables, pd.DataFrame(units)


def main() -> None:
    """Reread verified per-layer traces, including ordered support hashes."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not all(re.fullmatch("[A-Za-z0-9_-]+", v) for v in (args.trace, args.out)):
        p.error("Invalid run name")
    raw, cfg = native._read(args.trace)
    frame = _rates(native._paired(raw, cfg["args"]))
    tables, summary = _summarize(frame)
    root = native.RUNS / args.out
    root.mkdir(exist_ok=False)
    for key, df in (("summary", summary), ("tables", tables), ("splits", frame)):
        df.to_csv(root / f"{key}.csv", index=False, mode="x")
    print("Verified", len(frame), "within-split comparisons")


if __name__ == "__main__":
    main()
