"""Allocate changes among column groups, hidden correction and the final readout.

    python scripts/report_selective_components.py --trace a220_trace --out parts_273_dev
    python scripts/report_selective_components.py --trace a244_trace --out parts_273

Post-result descriptive analysis on an already observed complete 2x2x2 grid.
These are Shapley allocations of the metric change from a shared K-row subset,
not attribution to individual training rows or causal population effects.
"""

from __future__ import annotations

import argparse
import itertools
import re

import numpy as np
import pandas as pd

import study_selective_native as native


# ---- Three binary interventions, one fixed ordered support set
MASKS = ("subset", "columns", "barewrite", "both", "only", "late", "baredual", "dual")
FACTORS = ("column", "write", "output")
METRICS = ("d_auc", "d_logloss", "d_brier", "d_acc")
UNITS = ["suite", "family", "strict_source", "dataset", "profile", "band"]
IDS = [*UNITS, "split", "row_key", "sample_seed", "active_sha"]


def _effects(x: np.ndarray) -> dict[str, np.ndarray]:
    if x.ndim != 2 or x.shape[1] != 8 or not np.isfinite(x).all():
        raise ValueError("Expected complete 2x2x2 interventions")
    phi = np.zeros((len(x), 3), dtype=float)
    for order in itertools.permutations(range(3)):
        prev = 0
        for j in order:
            nxt = prev | (1 << j)
            phi[:, j] += (x[:, nxt] - x[:, prev]) / 6.
            prev = nxt
    np.testing.assert_allclose(phi.sum(1), x[:, -1] - x[:, 0], atol=1.e-10)
    records = {name: phi[:, j] for j, name in enumerate(FACTORS)}
    records.update(
        subset=x[:, 0], dual=x[:, 7], only=x[:, 4], baredual=x[:, 6],
        total=x[:, 7] - x[:, 0], output_only=x[:, 4] - x[:, 0],
        write_plain=x[:, 2] - x[:, 0], write_output=x[:, 6] - x[:, 4],
        write_columns=x[:, 3] - x[:, 1], write_full=x[:, 7] - x[:, 5],
        inputs_given_output=x[:, 7] - x[:, 4],
        interaction_write_output=.5 * (x[:, 6] - x[:, 4] - x[:, 2] + x[:, 0]
                                         + x[:, 7] - x[:, 5] - x[:, 3] + x[:, 1]),
    )
    return records


def _paired(pairs: pd.DataFrame) -> pd.DataFrame:
    part = pairs[pairs.reference.eq("dense") & pairs.point.isin(MASKS)].copy()
    part["band"] = np.where(part.n >= 16384, "long", "medium")
    if (not len(part) or part.duplicated([*IDS, "point"]).any() or part.groupby(IDS).size().ne(8).any()
            or part.groupby(IDS[:-1]).active_sha.nunique().ne(1).any() or part.active_sha.isna().any()):
        raise ValueError("Missing observations or mismatched ordered supports")
    grid = part.set_index([*IDS, "point"])[list(METRICS)].unstack("point")
    columns = {}
    for metric in METRICS:
        x = grid[metric].loc[:, list(MASKS)].to_numpy()
        for label, value in _effects(x).items():
            columns.setdefault(label, {})[metric] = value
    return pd.concat([pd.DataFrame(frame, index=grid.index).reset_index().assign(effect=effect)
                      for effect, frame in columns.items()], ignore_index=True)


# ---- Aggregate folds after draws; include deletion sensitivity and tail behavior
def _summarize(data: pd.DataFrame, repeats: int = 20000) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = UNITS + ["effect"]
    scores = list(METRICS)
    fold = data.groupby(columns + ["split"], as_index=False)[scores].mean()
    table = fold.groupby(columns, as_index=False)[scores].mean()
    out = []
    for key, block in table.groupby(["profile", "band", "effect"]):
        sections = list(block.groupby("suite"))
        if {"tabarena", "talent"}.issubset(set(block.suite)):
            source = block[block.strict_source].groupby("family", as_index=False)[scores].mean()
            if len(source):
                sections.append(("strict_source", source.assign(dataset=source.family)))
        for scope, frame in sections:
            row = dict(zip(["profile", "band", "effect"], key))
            worst, best = frame.d_auc.idxmin(), frame.d_auc.idxmax()
            row.update(scope=scope, units=len(frame), median=frame.d_auc.median(), worst=frame.at[worst, "d_auc"],
                       worst_name=frame.at[worst, "dataset"], best_name=frame.at[best, "dataset"],
                       wins=int(frame.d_auc.gt(0).sum()), lost_02=int(frame.d_auc.lt(-.2).sum()),
                       lost_05=int(frame.d_auc.lt(-.5).sum()))
            idx = np.random.default_rng(1789).integers(len(frame), size=(repeats, len(frame)))
            for field in scores:
                value = frame[field].to_numpy()
                row[field] = value.mean()
                row[field + "_lo"], row[field + "_hi"] = np.quantile(value[idx].mean(1), [.025, .975])
                row[field + "_drop_best_auc"] = frame.loc[frame.index != best, field].mean()
            out.append(row)
    return pd.DataFrame(out), table


def main() -> None:
    """Re-read the fixed primary traces and verify metric conservation by draw."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not all(re.fullmatch("[A-Za-z0-9_-]+", v) for v in (args.trace, args.out)):
        parser.error("Invalid record identifier")
    raw, cfg = native._read(args.trace)
    pairs = native._paired(raw, cfg["args"])
    records = _paired(pairs)
    summary, tables = _summarize(records)
    root = native.RUNS / args.out
    root.mkdir(exist_ok=False)
    summary.to_csv(root / "summary.csv", mode="x", index=False)
    tables.to_csv(root / "tables.csv", mode="x", index=False)
    print("Verified", len(records[IDS].drop_duplicates()), "complete paired factorials")


if __name__ == "__main__":
    main()
