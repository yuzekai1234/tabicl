"""Post-hoc global sensitivity to the amount of repeated regression evidence.

    python scripts/report_rars_reg_column_grid.py --source uj_regcolumns --out uj_reggrid

All arms, including controls without new columns, get the same grid. Never
choose a per-table weight. This is an evaluation of saved estimates and is
not part of the calibration or production classifier/regressor.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_append_inputs import COMMON
from _rars_column_mix import GRID
from _rars_reg_data import SEEDS, file_hash, outcomes, score, tasks
from _rars_reg_run import Prediction, destination, read_result
from predict_rars_continuous import digest
from report_rars_union_inputs import KEYS, MAIN, ROOT, UNIT, _read, cont


# ---- Score only already sealed results
INPUTS = ("native", "injected", *COMMON)
CURVES = ("own", "fixed", "constant")
POINT = [*KEYS, "trial"]
SIDE = ["method", "curve", "weight"]


def mix(a: np.ndarray, b: np.ndarray, coefficient: int) -> np.ndarray:
    """Replace a global fraction of an existing prediction, reproducing both endpoints exactly."""
    if a.shape != b.shape or coefficient not in GRID:
        raise ValueError("Unpaired predictions or unknown coefficient")
    if coefficient in (0, 100):
        return a if coefficient == 0 else b
    x, y = a.astype(np.float64), b.astype(np.float64)
    return x + (coefficient/100.)*(y-x)


def _inputs(
    ref: Prediction, cols: Prediction,
) -> Iterator[tuple[str, Prediction, str, str, str]]:
    yield "native", ref, "subset", "late", "late"
    yield "injected", ref, "write", "proposed", "fixed"
    for tag in COMMON:
        yield tag, cols, tag+"_only", tag, tag+"_fixed"


def _measure(
    shared: dict, ref: Prediction, cols: Prediction, truth: np.ndarray, seals: pd.DataFrame,
) -> Iterator[dict]:
    f = ref.means["reader"]
    price = sum(ref.bills["reader"].values())
    for name, panel, plain, own, fixed in _inputs(ref, cols):
        p = panel.means[plain]
        for curve, end in zip(CURVES, (own, fixed, "reader"), strict=True):
            target = f if end == "reader" else panel.means[end]
            # A constant mix still uses both neural and refit evidence. It does not borrow the native prefix.
            bill = sum(panel.bills[own if end == "reader" else end].values())
            for w in GRID:
                values = score(mix(p, target, w), truth)
                charge = bill
                if w == 0:
                    charge = sum(panel.bills[plain].values())
                if w == 100 and end == "reader":
                    charge = price
                if w == 0 or (w == 100 and end != "reader"):
                    row = seals.loc[plain if w == 0 else end]
                    if row.matrix != charge or row.rmse != values["rmse"] or row.r2 != values["r2"]:
                        raise ValueError(("Endpoint mismatch", shared, name, curve, w))
                yield dict(**shared, method=name, curve=curve, weight=w, rmse=values["rmse"], r2=values["r2"],
                           matrix=charge)


def _collect(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = json.loads((folder / "manifest.json").read_text())
    for key in ("receipts", "draws", "tables"):
        name = key+".csv"
        if file_hash(folder / name) != manifest[name]:
            raise ValueError("Changed reference report")
    stamps = _read(folder / "receipts.csv").set_index(POINT, verify_integrity=True)
    anchor = _read(folder / "draws.csv")
    anchor = anchor[anchor.method.ne("full")].set_index(POINT+["method"], verify_integrity=True).sort_index()
    if len(stamps) != 2940:
        raise ValueError("Incomplete archive")
    rows = []
    for suite in ("tabarena", "talent"):
        for task in tasks(suite):
            truth = outcomes(task)
            for proto in MAIN:
                for t in map(str, SEEDS):
                    key = suite, proto, task.name, task.split, t
                    seal = stamps.loc[key]
                    p, a = (destination(src, task, proto, t) for src in (cont.MAIN, cont.FOLDER))
                    if file_hash(p) != seal.main_sha or file_hash(a) != seal.file_sha:
                        raise ValueError(("Different original files", key))
                    meta, ref = read_result(p)
                    info, cols = read_result(a)
                    if (not np.array_equal(ref.ids, cols.ids) or len(ref.ids) != (seal.n+3)//4
                            or ref.diagnostics["evidence"] != seal.evidence
                            or cols.diagnostics["evidence"] != seal.evidence
                            or info["main_sha"] != seal.main_sha or meta["scores_sha"]["reader"] != digest(ref.means["reader"])):
                        raise ValueError(("Prediction changed", key))
                    rows.extend(_measure(dict(zip(POINT, key, strict=True)), ref, cols, truth, anchor.loc[key]))
        print(suite, len(rows), flush=True)
    data = pd.DataFrame(rows)
    if (data.duplicated(POINT+SIDE).any() or len(data) != 2940*len(INPUTS)*len(CURVES)*len(GRID)
            or not np.isfinite(data[["rmse", "r2", "matrix"]].to_numpy()).all()):
        raise ValueError("Incomplete grid")
    return data, _read(folder / "tables.csv")


# ---- A global coefficient for each benchmark metric is a favorable post-hoc bound
def aggregate(draws: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Use exactly equal weights for the three trials and then for each split."""
    keys = KEYS + SIDE
    cols = ["rmse", "r2", "matrix"]
    split = draws.groupby(keys, sort=True)
    if not split.size().eq(3).all():
        raise ValueError("Incomplete trials")
    by = split[cols].mean().reset_index().groupby(UNIT+SIDE, sort=True)
    counts = by.size()
    if (counts != np.where(counts.index.get_level_values("suite") == "tabarena", 30, 1)).any():
        raise ValueError("Missing folds")
    out = by[cols].mean().reset_index()
    if len(out) != 226*len(INPUTS)*len(CURVES)*len(GRID):
        raise ValueError("Missing table")
    for name in ("proposed", "full"):
        ref = reference[reference.method.eq(name)][UNIT+cols].rename(columns={c: name+"_"+c for c in cols})
        out = out.merge(ref, on=UNIT, how="left", validate="m:1")
    if (out.isna().any(axis=None) or (out[["rmse", "full_rmse", "proposed_rmse"]] <= 0).any(axis=None)):
        raise ValueError("Unpaired estimate or undefined ratio")
    out["ratio"] = out.rmse/out.full_rmse
    out["gain"] = 100.*(1.-out.proposed_rmse/out.rmse)
    out["symmetric"] = 200.*(out.rmse-out.proposed_rmse)/(out.rmse+out.proposed_rmse)
    out["dr2"] = out.proposed_r2-out.r2
    return out


def summarize(tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Positive gain means lower RMSE for the frozen deployed method than for the control."""
    grid = []
    for values, rows in tables.groupby(["suite", "protocol", *SIDE], sort=True):
        panel = dict(zip(["suite", "protocol", *SIDE], values, strict=True))
        wins, losses = (rows.gain > 1.e-10).sum(), (rows.gain < -1.e-10).sum()
        grid.append(dict(**panel, tables=len(rows), median_ratio=rows.ratio.median(), mean_ratio=rows.ratio.mean(),
                         r2=rows.r2.mean(), gain=rows.gain.mean(), median=rows.gain.median(), symmetric=rows.symmetric.mean(),
                         wins=wins, losses=losses, ties=len(rows)-wins-losses, dr2=rows.dr2.mean(),
                         saving=100.*(1.-rows.matrix.sum()/rows.full_matrix.sum()),
                         reference=(rows.proposed_rmse/rows.full_rmse).median(), reference_r2=rows.proposed_r2.mean()))
    data = pd.DataFrame(grid)
    limits = []
    for _, panel in data.groupby(["suite", "protocol", "method", "curve"]):
        if set(panel.weight) != set(GRID) or len(panel) != len(GRID):
            raise ValueError("Missing global weights")
        for metric in ("median_ratio", "r2", "mean_ratio", "gain", "symmetric"):
            best = panel.sort_values([metric, "weight"], ascending=[metric != "r2", False]).iloc[0]
            limits.append(dict(metric=metric, **best.to_dict()))
    return data, pd.DataFrame(limits)


def main() -> None:
    """Record the global diagnostic and all table-level comparisons without altering any predictions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not all(s.isidentifier() for s in (args.source, args.out)) or (ROOT / args.out).exists():
        parser.error("Fresh output and simple input name required")
    source, folder = ROOT / args.source, ROOT / args.out
    draws, reference = _collect(source)
    tables = aggregate(draws, reference)
    grid, oracle = summarize(tables)
    folder.mkdir()
    for name, frame in (("draws", draws), ("tables", tables), ("grid", grid), ("oracle", oracle)):
        frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.17g", lineterminator="\n")
    record = dict(source=file_hash(source / "manifest.json"), script=file_hash(Path(__file__)),
                  draws=len(draws), tables=len(tables), files={f.name: file_hash(f) for f in folder.glob("*.csv")})
    (folder / "manifest.json").write_text(json.dumps(record, sort_keys=True, indent=2)+"\n")
    print("verified draws", len(draws), "table entries", len(tables), "global curves", len(grid))


if __name__ == "__main__":
    main()
