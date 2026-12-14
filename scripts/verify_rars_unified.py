"""Reconstruct the main and nested-read comparisons from portable per-table ledgers.

    python scripts/verify_rars_unified.py --out review --panels classification single
    python scripts/verify_rars_unified.py --out roundtrip --docs

Run on A800 after scoring. This check is independent of the measurement and
evaluation packages and never loads predictions, models or labels. The
`--docs` option expects only the compact CSVs shipped with this worktree.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ---- Re-read only table-level data
BASE = Path(__file__).resolve().parents[1]
VALUE = BASE / "results" / "value"
ROOT = BASE / "results" / "unified"
FOLDERS = {
    "classification": VALUE / "union" / "report",
    "paper": ROOT / "uj_paper",
    "single": ROOT / "uj_single",
    "read_classification": VALUE / "union_access" / "report",
    "read_regression": ROOT / "uj_access",
}
COUNTS = {"tabarena": (38, 13), "talent": (200, 100)}
DOSE = ("p25_", "p50_", "p100_")
METRICS = {"acc": 100., "auc": 1., "logloss": -1.}


def _pick(data: pd.DataFrame, **filters: object) -> pd.Series:
    for key, value in filters.items():
        data = data[data[key] == value]
    if len(data) != 1:
        raise ValueError(("Uniqueness", filters, len(data)))
    return data.iloc[0]


def _require(*conditions: bool) -> None:
    if not all(conditions):
        raise ValueError(("Verification failure", conditions))


def _rows(n: np.ndarray, k: np.ndarray) -> None:
    # Each split rounds up separately. These numbers are table averages.
    residual = k - n*.25
    _require(np.all(residual >= -1.e-9), np.all(residual <= .75+1.e-9))


def _matches(row: pd.Series, values: dict) -> None:
    for key, value in values.items():
        if not np.isfinite(value) or not np.isclose(row[key], value, atol=1.e-9, rtol=1.e-10):
            raise ValueError((key, row[key], value))


def _counts(x: np.ndarray, tol: float) -> dict:
    w, l = int((x > tol).sum()), int((x < -tol).sum())
    return dict(wins=w, ties=len(x)-w-l, losses=l)


def _paired(
    row: pd.Series, delta: np.ndarray, tol: float, prefix: str, details: dict,
) -> dict:
    count = _counts(delta, tol)
    mean = float(delta.mean())
    median = float(np.median(delta))
    _matches(row, {**count, "tables": len(delta), prefix+"delta": mean, prefix+"median": median})
    return dict(**details, tables=len(delta), delta=mean, median=median, **count,
                low=row[prefix+"low"], high=row[prefix+"high"])


def _increases(row: pd.Series, arrays: list[np.ndarray], tol: float, details: dict) -> dict:
    a, b, c = arrays
    steps = {"first": b-a, "next": c-b, "total": c-a}
    changes = {tag+"_"+s: v for tag, diff in steps.items() for s, v in _counts(diff, tol).items()}
    changes.update(tables=len(a), both=int(((b-a > tol) & (c-b > tol)).sum()),
                   weak=int(((b-a >= -tol) & (c-b >= -tol)).sum()),
                   both_worse=int(((b-a < -tol) & (c-b < -tol)).sum()))
    _matches(row, changes)
    return dict(**details, **changes)


# ---- Independent reconstruction of the classification suites
def _classes(
    files: dict[str, pd.DataFrame], suite: str, read: bool, records: list, increments: list,
) -> None:
    part = files["tables"]
    part = part[part.suite == suite].set_index("dataset", verify_integrity=True)
    _require(len(part) == COUNTS[suite][0])
    _rows(part.n.to_numpy(), part.k.to_numpy())
    groups = [("all", "acc", part)]
    if suite == "tabarena":
        groups += [("binary", "auc", part[part.c == 2]), ("multi", "logloss", part[part.c > 2])]
        _require(len(groups[1][2]) == 30, len(groups[2][2]) == 8)
    for band, metric, panel in groups:
        factor = METRICS[metric]
        args = dict(suite=suite, band=band)
        meta = dict(task="classification", suite=suite, protocol="single", metric=metric)
        total = panel.full_flops.sum()
        for prefix in (DOSE if read else ("",)):
            name = prefix+"proposed"
            a = panel[prefix+"late_"+metric].to_numpy()
            b = panel[name+"_"+metric].to_numpy()
            _require(np.isfinite(a).all(), np.isfinite(b).all())
            delta = factor*b-factor*a
            saving = 100.*(1.-panel[name+"_flops"].sum()/total)
            score = _pick(files["summary"], **args, arm=name)
            _matches(score, {metric: b.mean(), "tables": len(panel), "total_save": saving})
            paired = _pick(files["paired"], **args, metric=metric, control=prefix+"late", arm=name)
            details = dict(**meta, read=prefix[:-1] or "main", full=panel["full_"+metric].mean(),
                           control_score=a.mean(), treatment_score=b.mean(), deployment_score=b.mean(),
                           deployment_save_pct=saving,
                           control=prefix+"late", treatment=name, unit="pp" if metric == "acc" else "absolute")
            records.append(_paired(paired, delta, 1.e-12, "", details))
        if read:
            row = _pick(files["increments"], **args, metric=metric, arm="proposed")
            vals = [factor * panel[p+"proposed_"+metric].to_numpy() for p in DOSE]
            increments.append(_increases(row, vals, 1.e-12, meta))


# ---- Regression uses ratios of table averages, not averages of single-draw ratios
def _real(
    files: dict[str, pd.DataFrame], suite: str, proto: str, read: bool, records: list, increments: list,
) -> None:
    t = files["tables"]
    t = t[(t.suite == suite) & (t.protocol == proto)]
    rmse = t.pivot(index="name", columns="method", values="rmse")
    _require(len(rmse) == COUNTS[suite][1], not rmse.isna().any().any(),
             (t.folds == (30 if suite == "tabarena" else 1)).all())
    args = dict(protocol=proto, suite=suite, scope="all")
    meta = dict(task="regression", suite=suite, protocol=proto, metric="rmse")
    full = rmse.full.to_numpy()
    _require((full > 0.).all())
    for prefix in (DOSE if read else ("",)):
        name = prefix+"proposed"
        own = t[t.method == name].set_index("name").loc[rmse.index]
        _rows(own.n.to_numpy(), own.k.to_numpy())
        ratio = rmse[name].to_numpy()/full
        saving = 100.*(1.-own.matrix.sum()/own.full_matrix.sum())
        score = _pick(files["summary"], **args, method=name)
        _matches(score, dict(r2=own.r2.mean(), tables=len(rmse), median_ratio=np.median(ratio),
                             total_save_pct=saving))
        for left, right in (("late", "fixed"), ("matched", "proposed"), ("late", "proposed")):
            a = rmse[prefix+left].to_numpy()
            b = rmse[prefix+right].to_numpy()
            _require((a > 0.).all())
            paired = _pick(files["paired"], **args, control=prefix+left, method=prefix+right)
            details = dict(**meta, read=prefix[:-1] or "main", full=1., control_score=np.median(a/full),
                           treatment_score=np.median(b/full), deployment_score=np.median(ratio),
                           deployment_save_pct=saving, control=prefix+left,
                           treatment=prefix+right, unit="relative_pct")
            records.append(_paired(paired, 100.*(1.-b/a), 0., "rmse_pct_", details))
    if read:
        row = _pick(files["increments"], **args, method="proposed")
        vals = [-rmse[p+"proposed"].to_numpy() for p in DOSE]
        increments.append(_increases(row, vals, 0., meta))


def main() -> None:
    """Save the independently reassembled contrasts and improve-both counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", choices=tuple(FOLDERS), nargs="+", default=list(FOLDERS))
    parser.add_argument("--docs", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if len(args.panels) != len(set(args.panels)) or not args.out.isidentifier():
        raise ValueError("Duplicate panel or invalid output")
    results, increments = [], []
    for panel in args.panels:
        folder = BASE / "docs" / "rars_unified" / panel if args.docs else FOLDERS[panel]
        read = panel.startswith("read_")
        pieces = ["tables", "summary", "paired"] + (["increments"] if read else [])
        data = {k: pd.read_csv(folder / (k+".csv"), float_precision="round_trip") for k in pieces}
        for suite in COUNTS:
            if "classification" in panel:
                _classes(data, suite, read, results, increments)
            else:
                for protocol in (("paper", "single") if read else (panel,)):
                    _real(data, suite, protocol, read, results, increments)
        print("checked", panel, flush=True)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(results).to_csv(out / "verified.csv", index=False)
    if increments:
        pd.DataFrame(increments).to_csv(out / "increments.csv", index=False)
    print("verified", len(results), "increments", len(increments))


if __name__ == "__main__":
    main()
