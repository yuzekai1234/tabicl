"""Post-hoc bounds on matching injection with convex combinations of unwritten estimates.

    python scripts/report_rars_reg_envelope.py --source final_union --out final_union_bounds

Only run after report_rars_reg_union.py on A800. This module consumes sealed
predictions and never emits a predictor, predictions or weights. All adaptive
readout endpoints retain the same original per-query weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from _rars_reg_data import SEEDS, file_hash, outcomes, tasks
from _rars_reg_run import destination, read_result
from report_rars_regression import _scopes
from study_rars_reg_bank import PANELS, ROOT
from study_rars_reg_union import FOLDER

POINTS = ("subset", "reader", "late", "previous_late", "prior")
NAMES = ("full", "late", "fixed", "proposed")
OBJECTIVES = ("ratio", "one_minus_r2")
UNIT = ["suite", "protocol", "name"]


# ---- Convex minimization over a simplex
def objective(data: np.ndarray, w: np.ndarray, squared: bool) -> tuple[float, np.ndarray]:
    """Return a convex error and a supporting gradient at the feasible point w."""
    projected = data @ w
    if squared:
        values = np.square(projected).sum(1)
        derivative = 2. * projected
    else:
        values = np.linalg.norm(projected, axis=1)
        # The zero vector is a valid subgradient of a zero norm.
        derivative = projected / np.where(values > 0., values, 1.)[:, None]
    return values.mean(), np.einsum("ijk,ij->k", data, derivative)/len(data)


def bracket(data: np.ndarray, squared: bool) -> tuple[float, float]:
    """Certify the value independently of optimizer success using simplex support planes."""
    k = data.shape[2]
    starts = np.eye(k)
    initial = np.array([objective(data, w, squared)[0] for w in starts])
    scale = max(1.e-10, min(initial))
    hi = float(min(initial))
    lo = 0.

    def scaled(w: np.ndarray) -> tuple[float, np.ndarray]:
        value, grad = objective(data, w, squared)
        return value/scale, grad/scale

    for init in (starts[initial.argmin()], np.ones(k)/k, *starts):
        sol = minimize(scaled, init, jac=True, method="SLSQP", bounds=[(0., 1.)]*k,
                       constraints=[dict(type="eq", fun=lambda t: t.sum()-1., jac=lambda t: np.ones(k))],
                       options=dict(maxiter=300, ftol=1.e-14))
        if not np.isfinite(sol.x).all():
            continue
        w = sol.x.clip(0., 1.)
        if not w.sum():
            continue
        w /= w.sum()
        value, grad = objective(data, w, squared)
        lo = max(lo, value-grad@w+grad.min())
        hi = min(hi, value)
        if hi-lo < 1.e-9 * max(1., hi):
            break
    if not np.isfinite(hi) or lo > hi + 1.e-10*max(1., hi):
        raise ValueError(("Numerical infeasibility", lo, hi))
    return min(lo, hi), hi


# ---- Local representability and additive MSE decomposition
def _gain(error: np.ndarray, delta: np.ndarray, var: float) -> float:
    return -float(np.mean((2.*error + delta)*delta))/var


def directions(truth: np.ndarray, means: dict) -> dict:
    """Decompose the same-weight change without using outcomes to select directions."""
    y0, y1 = means["late"], means["fixed"]
    z, a = y1 - y0, y0-truth
    var = float(np.var(truth))
    if var <= 0:
        raise ValueError("R2 decomposition requires a nonconstant outcome")
    total = _gain(a, z, var)
    data = dict(total=total, energy=np.mean(z*z)/var)
    for k in (3, 5):
        vectors = np.column_stack([means[t]-y0 for t in POINTS[:k] if t != "late"])
        basis, s, _ = np.linalg.svd(vectors, full_matrices=False)
        rank = int((s > np.finfo(float).eps * max(vectors.shape) * s[0]).sum())
        basis = basis[:, :rank]
        parallel = basis @ (basis.T @ z)
        perpendicular = z-parallel
        outside = float((perpendicular @ perpendicular)/(z @ z)) if z.any() else 0.
        if outside < 0. or outside > 1.+1.e-10:
            raise ValueError("Orthogonal energy out of range")
        explained, unique = _gain(a, parallel, var), _gain(a, perpendicular, var)
        if not np.isclose(explained+unique, total, atol=1.e-10, rtol=1.e-9):
            raise ValueError("Invalid MSE decomposition")
        data.update({f"{tag}_{k}": value for tag, value in dict(rank=rank, energy_fraction=outside,
                     parallel=explained, perpendicular=unique).items()})
    low = np.minimum(means["subset"], means["reader"])
    high = np.maximum(means["subset"], means["reader"])
    for label in ("fixed", "proposed"):
        y = means[label]
        outer = (y < low) | (y > high)
        data[label+"_outside"] = outer.mean()
        data[label+"_outside_gain"] = _gain(a, (y-y0)*outer, var)
        data[label+"_inside_gain"] = _gain(a, (y-y0)*~outer, var)
    return data


def _load(source: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    manifest = json.loads((source / "manifest.json").read_text())
    for name in ("receipts.csv", "tables.csv"):
        if file_hash(source / name) != manifest["artifacts"][name]:
            raise ValueError("Inconsistent report inputs")
    tables = pd.read_csv(source / "tables.csv")
    receipts = pd.read_csv(source / "receipts.csv", dtype={"part": str, "split": str})
    return manifest, receipts, tables


def _records(manifest: dict, receipts: pd.DataFrame, tables: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    checked = receipts.set_index([*UNIT, "split", "part"], verify_integrity=True)
    full = tables[tables.method == "full"].set_index(UNIT, verify_integrity=True)
    calls, diagnostic = {}, []
    for suite in PANELS[manifest["panel"]]:
        for task in tasks(suite):
            truth = outcomes(task)
            for proto in manifest["protocols"]:
                unit = (suite, proto, task.name)
                den = full.loc[unit, "rmse"]
                scale = np.std(truth)
                if den <= 0. or scale <= 0.:
                    raise ValueError("Continuous bounds need nonzero reference RMSE and variance")
                for trial in SEEDS:
                    path = destination(FOLDER, task, proto, str(trial))
                    uid = (*unit, task.split, str(trial))
                    if file_hash(path) != checked.loc[uid, "sha256"]:
                        raise ValueError(("Archive changed after scoring", uid))
                    _, pred = read_result(path)
                    values = {t: v.astype(np.float64) for t, v in pred.means.items()}
                    err = np.column_stack([values[t]-truth for t in POINTS])/np.sqrt(len(truth))
                    reduced = np.linalg.qr(err, mode="r")
                    if len(reduced) < len(POINTS):
                        reduced = np.pad(reduced, ((0, len(POINTS)-len(reduced)), (0, 0)))
                    if not np.allclose(reduced.T@reduced, err.T@err, atol=1.e-12, rtol=1.e-9):
                        raise ValueError("Reduction changed unweighted squared errors")
                    calls.setdefault(unit, []).append(np.stack((reduced/den, reduced/scale)))
                    diagnostic.append(dict(suite=suite, protocol=proto, name=task.name, split=task.split,
                                           trial=trial, **directions(truth, values)))
    return calls, pd.DataFrame(diagnostic)


# ---- Bound each table and each suite with exact table-level weighting
def _bound(data: np.ndarray, key: str, references: dict) -> dict:
    squared = key == "one_minus_r2"
    lo, hi = bracket(data, squared)
    out = dict(lo=lo, hi=hi, width=hi-lo, **references)
    if data.shape[2] >= 3:
        control = objective(data, np.eye(data.shape[2])[2], squared)[0]
        if not np.isclose(control, references["late"], rtol=5.e-10, atol=1.e-10):
            raise ValueError(("Transformed objective differs from ledger", control, references["late"]))
        if hi > control + 1.e-9:
            raise ValueError("Pure-output feasible solution ignored")
    for tag in ("fixed", "proposed"):
        out[tag+"_advantage_lo"] = lo-references[tag]
        out[tag+"_advantage_hi"] = hi-references[tag]
    return out


def summarize(calls: dict, tables: pd.DataFrame, diagnostic: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Evaluate a global oracle and separately one oracle per task with the same feasible set."""
    detail, summary, associations = [], [], []
    directions_by_table = diagnostic.groupby(UNIT, as_index=False).mean(numeric_only=True).drop(columns=["trial"])
    for (suite, proto), group in tables.groupby(["suite", "protocol"]):
        scores = {}
        local = directions_by_table.query("suite == @suite and protocol == @proto").set_index("name")
        for j, key in enumerate(OBJECTIVES):
            for name, subset in group.groupby("name"):
                index = (suite, proto, name)
                data = np.stack(calls[index])[:, j]
                base = subset.set_index("method")
                values = base.vs_full if j == 0 else 1.-base.r2
                if j == 1 and not np.isclose(values.late-values.fixed, local.loc[name, "total"],
                                              rtol=1.e-9, atol=1.e-10):
                    raise ValueError(("R2 ledger mismatch", name))
                refs = {a: values[a] for a in NAMES}
                for k in (2, 3, 5):
                    result = _bound(data[:, :, :k], key, refs)
                    scores[name, k] = result
                    detail.append(dict(suite=suite, protocol=proto, name=name, objective=key, endpoints=k, **result))
            for scope, frame in _scopes(group):
                names = sorted(frame.name.unique())
                if j == 0:
                    associations.append(dict(suite=suite, protocol=proto, scope=scope, tables=len(names),
                                             **local.loc[names].mean(numeric_only=True).to_dict()))
                blocks = [np.stack(calls[suite, proto, name])[:, j] for name in names]
                if len(set(map(len, blocks))) != 1:
                    raise ValueError("Implicit weighting by fold count")
                matrix = np.concatenate(blocks)
                for k in (2, 3, 5):
                    by = pd.DataFrame([scores[name, k] for name in names])
                    refs = {t: by[t].mean() for t in NAMES}
                    result = _bound(matrix[:, :, :k], key, refs)
                    if by.lo.mean() > result["hi"] + 1.e-9:
                        raise ValueError("Per-table optimum incompatible with global score")
                    for t in ("fixed", "proposed"):
                        wins = int((by[t+"_advantage_lo"] > 1.e-9).sum())
                        losses = int((by[t+"_advantage_hi"] < -1.e-9).sum())
                        result[t+"_wins"] = wins
                        result[t+"_losses"] = losses
                        result[t+"_unclear"] = len(by)-wins-losses
                    summary.append(dict(suite=suite, protocol=proto, scope=scope, objective=key, endpoints=k,
                                        tables=len(by), table_lo=by.lo.mean(), table_hi=by.hi.mean(), **result))
    return dict(summary=pd.DataFrame(summary), tables=pd.DataFrame(detail),
                directions=directions_by_table, groups=pd.DataFrame(associations), draws=diagnostic)


def main() -> None:
    """Report only bounds, scores and geometric diagnostics, with no oracle weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.source.isidentifier() or not args.out.isidentifier():
        raise ValueError("Expected local report names")
    manifest, receipts, tables = _load(ROOT / args.source)
    calls, diagnostic = _records(manifest, receipts, tables)
    print("verified", len(diagnostic), flush=True)
    report = summarize(calls, tables, diagnostic)
    out = ROOT / args.out
    out.mkdir(exist_ok=False)
    for tag, frame in report.items():
        frame.to_csv(out / (tag+".csv"), index=False, lineterminator="\n", float_format="%.17g")
    print("largest global interval", report["summary"].width.max())
    print("largest table interval", report["tables"].width.max())
    print("complete", flush=True)


if __name__ == "__main__":
    main()
