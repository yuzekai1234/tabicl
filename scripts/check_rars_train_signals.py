"""Post-score diagnostic of simple target relationships using training rows only.

    python scripts/check_rars_train_signals.py --out paper_v2 --dest train_signals

Run on official training partitions (r0f0 and TALENT train). For each
draw, use the omitted rows to fit two affine functions and one single-column lookup. Report errors
on the selected training rows only. This does not modify the benchmark.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_reg_data import SEEDS, digest_ids, file_hash, inputs, tasks
from _rars_reg_review import check, verified
from _rars_reg_run import SUITES, destination, experiment
from replay_rars_regression import mask_outcomes
from report_rars_regression import _export


# ---- No numeric columns means both probes use the omitted-set mean
def _affine(x: np.ndarray, y: np.ndarray, ids: np.ndarray) -> dict[str, float]:
    """Estimate only on U. Score the selected A; no query rows enter this function."""
    omitted = np.setdiff1d(np.arange(len(y)), ids)
    check(len(omitted) >= 2 and y[ids].std() > 0., "Undefined training scale")
    train = x[omitted]
    valid = np.isfinite(train)
    mu = np.where(valid, train, 0.).sum(0) / valid.sum(0).clip(min=1)
    centered = np.where(np.isfinite(x), x - mu, 0.)
    scale = centered[omitted].std(0)
    keep = scale > 0.
    z = centered[:, keep] / scale[keep]
    center = y[omitted].mean()
    single = joint = np.zeros(len(ids))
    if z.shape[1]:
        u = z[omitted]
        b = y[omitted] - center
        slope = (u.T @ b) / len(omitted)
        best = int(np.argmax(np.abs(slope)))
        single = z[ids, best] * slope[best]
        joint = z[ids] @ np.linalg.lstsq(u, b, rcond=1.e-10)[0]

    def relative(offset: np.ndarray) -> float:
        return float(np.mean(np.square(y[ids] - (center + offset))) ** .5 / y[ids].std())

    return dict(single=relative(single), joint=relative(joint))


# ---- Try a single-column group mean, with no labels of selected rows used to choose it
def _lookup(frame: pd.DataFrame, y: np.ndarray, ids: np.ndarray) -> dict[str, float | int]:
    """Select a column by leave-one-out error within U, then score its lookup on A."""
    omitted = np.setdiff1d(np.arange(len(y)), ids)
    check(frame.shape[1] > 0 and len(omitted) >= 2 and y[ids].std() > 0., "Undefined training scale")
    fit = y[omitted]
    leave_one_out = (fit.sum() - fit) / (len(fit) - 1)
    best = float("inf")
    prediction, coverage = np.zeros(len(ids)), 0.
    chosen = -1
    for position, (_, column) in enumerate(frame.items()):
        # Factorization only denotes equality. Unseen values always get the U mean.
        labels, levels = pd.factorize(column, sort=False, use_na_sentinel=False)
        source = labels[omitted]
        count = np.bincount(source, minlength=len(levels))
        total = np.bincount(source, weights=fit, minlength=len(levels))
        estimates = np.divide(total[source] - fit, count[source] - 1, out=leave_one_out.copy(),
                              where=count[source] > 1)
        error = float(np.mean((estimates - fit) ** 2))
        if error < best:
            best = error
            chosen = position
            targets = labels[ids]
            seen = count[targets] > 0
            prediction = np.divide(total[targets], count[targets], out=np.full(len(ids), fit.mean()), where=seen)
            coverage = float(seen.mean())
    check(np.isfinite(best), "No finite training means")
    # Only after freezing the column, count exact one-to-many mappings on the training table.
    groups = pd.factorize(frame.iloc[:, chosen], sort=False, use_na_sentinel=False)[0]
    distinct = pd.Series(y).groupby(groups).nunique()
    return dict(lookup=float(np.mean((prediction - y[ids]) ** 2) ** .5 / y[ids].std()), coverage=coverage,
                lookup_col=chosen, levels=len(distinct), targets=int(pd.Series(y).nunique()),
                ambiguous=int((distinct > 1).sum()))


# ---- Use the pre-score manifest to recover the exact training partitions
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--dest", required=True, help="New output name under RARS_RESULTS")
    args = parser.parse_args()
    base, dest = experiment(args.out), experiment(args.dest)
    check(not dest.exists(), "Use a fresh directory")
    meta, frames = verified(base / "blind", ("files",))
    check(meta["check_only"] and meta["out"] == args.out, "Expected blind inventory")
    index = frames["files"].set_index(["suite", "name", "split", "protocol", "part"])
    rows = []
    for suite in SUITES:
        for task in tasks(suite, 1):
            if task.split not in ("test", "r0f0"):
                continue
            with mask_outcomes(task):
                table, digest = inputs(task)
                x = table.x.select_dtypes(include="number").to_numpy(dtype=float, na_value=np.nan)
                for part in map(str, SEEDS):
                    path = destination(base, task, "single", part)
                    key = (suite, task.name, task.split, "single", part)
                    check(digest == index.at[key, "data_sha"] and file_hash(path) == index.at[key, "sha256"],
                          "Data or archive mismatch")
                    with np.load(path, allow_pickle=False) as stored:
                        ids = stored["ids"]
                        info = json.loads(str(stored["metadata"]))
                    check(digest_ids(ids) == index.at[key, "support_sha"], "Mismatched support")
                    risk = info["diagnostics"]["risk"] / table.y[ids].std()
                    rows.append(dict(suite=suite, dataset=task.name, split=task.split, trial=part, n=len(x), k=len(ids),
                                     numeric=x.shape[1], oof=risk, **_affine(x, table.y, ids),
                                     **_lookup(table.x, table.y, ids)))
    draws = pd.DataFrame(rows)
    measures = ["single", "joint", "lookup", "coverage", "oof"]
    summary = draws.groupby(["suite", "dataset", "split", "n", "k", "numeric"])[measures].mean()
    check(len(summary) == 113 and len(draws) == 339 and np.isfinite(summary.to_numpy()).all(), "Incomplete probes")
    check((draws.groupby(["suite", "dataset"]).trial.nunique() == len(SEEDS)).all(), "Incomplete draws")
    _export(dest, dict(draws=draws, tables=summary.reset_index()),
            dict(code=file_hash(Path(__file__)), blind=file_hash(base / "blind/manifest.json")))
    print(summary.nsmallest(10, "oof").to_string())


if __name__ == "__main__":
    main()
