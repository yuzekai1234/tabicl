"""Paired quality summaries across the seed grid in replicate_selective.py.

From the A800 checkout:
    python scripts/summarize_selective_repeats.py --grid a50_regions --out paired_50
    python scripts/summarize_selective_repeats.py --grid a50_regions --out paired_50_uniform \
        --reference compact_region4_plain_uniform

Each trial compares to its own full model or to the requested control at
the same K. Average across seeds per dataset before bootstrapping tables.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re

import numpy as np
import pandas as pd

from _selective_splits import LONGDEV
from benchmark_selective_frontier import LOGS, RESULTS
from summarize_selective import DESIGN, KEY, MEASURES, _read, _resample


# ---- Pairing
def _pair(data: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Preserve each seed as a paired block, including all support diagnostics."""
    keys = [*KEY, *DESIGN]
    if reference != "full":
        keys.append("k")
        data = data[data.method != "full"]
    anchor = data.loc[data.method == reference, [*keys, *MEASURES]]
    result = data.merge(anchor, on=keys, how="left", validate="many_to_one", suffixes=("", "_ref"))
    if not np.isfinite(result[MEASURES + [m + "_ref" for m in MEASURES]].to_numpy()).all():
        raise ValueError("Nonfinite metric or reference missing from matched trial")
    for column in MEASURES:
        ratio = 1 if column == "logloss" else 100
        result["d_" + column] = ratio * (result[column] - result[column + "_ref"])
    result["active_fraction"] = np.where(result.k == 0, 1, result.planned_k / result.n_train)
    result["total_fraction"] = result.support_slots / (result.n_train * result.views)
    result["coverage"] = result.unique_support / result.n_train
    return result


def _read_grid(name: str, reference: str) -> pd.DataFrame:
    logdir = LOGS / name
    if (logdir / "exit_code").read_text().strip() != "0":
        raise ValueError("Only completed grids are comparable")
    grid = json.loads((logdir / "grid.json").read_text())
    if reference not in grid["methods"]:
        raise ValueError("Unknown control")
    requested = {(m, k, d) for m in grid["methods"] for k in ([0] if m == "full" else grid["ks"])
                 for d in LONGDEV}
    source = None
    items = []
    for view_seed, trial in itertools.product(grid["view_seeds"], grid["sample_seeds"]):
        run = f"{name}_v{view_seed}_s{trial}"
        data, args, errors = _read(run, "longdev")
        hashes = json.loads((RESULTS / run / "longdev_00.json").read_text())["sha256"]
        if source is not None and hashes != source:
            raise ValueError("Source code or weights changed between trials")
        source = hashes
        if (args["seed"] != view_seed or args["sample_seed"] != trial or args["n_estimators"] != grid["views"]
                or errors or len(data) != len(requested) or set(zip(data.method, data.k, data.dataset)) != requested
                or any(args[k] != grid[k] for k in ("methods", "ks", "max_test", "max_train", "amp"))):
            raise ValueError(f"Failed, missing or inconsistent grid entry: {run}")
        items.append(_pair(data, reference).assign(trial=trial, view_seed=view_seed))
    return pd.concat(items, ignore_index=True)


# ---- Equal-weight dataset means
def _summary(rows: pd.DataFrame, run: str, draws: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Report individual replications and dataset-level means with paired intervals."""
    cols = [
        *DESIGN, *MEASURES, *["d_" + c for c in MEASURES], "active_fraction", "unique_support", "coverage",
        "support_slots", "route_max", "effective_views", "total_fraction",
    ]
    cols.extend(c for c in ("contexts", "active_queries") if c in rows)
    by_seed = rows.groupby(["method", "k", "view_seed", "trial"], as_index=False)[cols].mean()
    by_table = rows.groupby(["method", "k", "dataset"], as_index=False)[cols].mean()
    summaries = []
    for (method, k), tables in by_table.groupby(["method", "k"]):
        reps = by_seed[(by_seed.method == method) & (by_seed.k == k)]
        record = dict(
            run=run, method=method, k=k, datasets=len(tables), replications=len(reps),
            lowest_trial=reps.d_auc.min(), highest_trial=reps.d_auc.max(),
            worst=tables.loc[tables.d_auc.idxmin(), "dataset"], worst_pp=tables.d_auc.min(),
            loss_1pp=int((tables.d_auc < -1).sum()), loss_5pp=int((tables.d_auc < -5).sum()),
            max_active_fraction=tables.active_fraction.max(),
        )
        for c in cols:
            if c.startswith("d_"):
                record[c], record[c + "_lo"], record[c + "_hi"] = _resample(tables[c], draws)
            else:
                record[c] = tables[c].mean()
        summaries.append(record)
    return pd.DataFrame(summaries), by_table, by_seed


def main() -> None:
    """Export scores, paired differences and seed variability without selecting winners."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grid", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reference", default="full")
    p.add_argument("--draws", type=int, default=10000)
    args = p.parse_args()
    if args.draws < 1000 or not all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in (args.grid, args.out)):
        p.error("Invalid grid or bootstrap size")
    rows = _read_grid(args.grid, args.reference)
    summary, by_table, by_seed = _summary(rows, args.grid, args.draws)
    root = RESULTS / args.out
    root.mkdir(exist_ok=False)
    for label, data in (("summary", summary), ("by_table", by_table), ("by_seed", by_seed), ("pairs", rows)):
        data.to_csv(root / f"{label}.csv", index=False, mode="x")
    with (root / "args.json").open("x") as fp:
        json.dump(vars(args), fp, indent=2)
    print(f"Saved {len(rows)} pairs and {len(summary)} table-level comparisons to {root}")


if __name__ == "__main__":
    main()
