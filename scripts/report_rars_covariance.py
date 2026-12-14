"""How much does the individual forest covariance add given a fixed strong fusion?

    python scripts/report_rars_covariance.py --out uj_cov

Training panels only. Receipts include the original and added energy of all
three recipient cohorts. All RMSE contrasts use a common original denominator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_forest_covariance import BASE, STATS
from _rars_lab import RUNS
from _rars_reg_data import file_hash
from report_rars_cascade import _classroom
from report_rars_matched_folds import _changes, _comparisons
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _continuous
from study_rars_covariance import DISCRETE, REAL
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Check evidence energies and the original donor for every comparison
CONTROLS = ("pad", "sign", "reverse", "mean", "structure", "raw_var", "se", "separate")


def _checks(row: dict, trace: torch.Tensor, kind: str, views: int) -> list[dict]:
    if (row["k"] != (row["n"]+3)//4 or views < 1 or trace.shape != (views, 3, len(STATS))
            or trace.dtype != torch.float64 or not torch.isfinite(trace).all()):
        raise ValueError("Receiver telemetry missing")
    width = DISCRETE if kind == "classification" else REAL
    results = []
    for j, view in enumerate(trace.tolist()):
        for name, obs in zip(("a", "b", "query"), view, strict=True):
            info = dict(zip(STATS, obs, strict=True))
            v, b, g = info["v_base"], info["v_tree"], info["g"]
            if (info["width"] != width or info["rows"] != row["k"]+row["q"]
                    or not 0. <= info["reversal"] <= 1. or not 0. <= g <= 1.
                    or not np.isclose(g*g, v/max(v+b, 1.e-15), rtol=2.e-6, atol=1.e-9)
                    or not np.isclose(info["v_added"], b*g*g, rtol=2.e-6, atol=1.e-9)
                    or info["v_added"] > v*1.00001+1.e-12
                    or info["v_mean"] and not np.isclose(info["v_mean"], info["v_added"], rtol=2.e-6, atol=1.e-9)):
                raise ValueError("Bad gate, score shape or energy")
            results.append(dict(family=kind, suite=row["suite"], dataset=row["dataset"], trial=row["trial"],
                                n=row["n"], k=row["k"], q=row["q"], view=j, cohort=name, **info))
    return results


def _receipts() -> pd.DataFrame:
    results = []
    for i in (1, 2, 3):
        folder = RUNS / f"qcov{i}"
        for row in _classroom(folder.name).values():
            trace = torch.load(folder / f"{row['id']}.pt", map_location="cpu", weights_only=True)
            results.extend(_checks(row, trace, "classification", 1+(row["c"] > 10)))
    for task, trial in schedule(["internal"]):
        row = torch.load(result_path(ROOT / "rcov1", task, trial), map_location="cpu", weights_only=True)
        if row["protocol"] != "single" or row["mode"] != "covariance":
            raise ValueError("Unexpected regression panel")
        results.extend(_checks(row, row["similarity"], "regression", row["diagnostics"]["views"]))
    table = pd.DataFrame(results)
    keys = ["family", "suite", "dataset", "trial"]
    if len(table[keys].drop_duplicates()) != 912 or table.duplicated([*keys, "view", "cohort"]).any():
        raise ValueError("Incomplete receipt grid")
    return table


def _advance(summary: pd.DataFrame) -> dict:
    candidates = []
    cls = summary[summary.band.isin(["tabarena", "talent"]) & (summary.contrast == "fixed60")]
    reg = summary[(summary.band == "all") & (summary.contrast == "fixed0")]
    for arm in ("cov", "raw_var", "se", "separate"):
        sample = cls[cls.arm == arm].sort_values(["band", "metric"])
        pad = cls[cls.arm == "pad"].sort_values(["band", "metric"])
        tl, = sample[sample.band == "talent"].to_dict("records")
        if len(sample) != 4 or len(pad) != 4:
            raise ValueError("Need four classification metrics")
        favorable = (sample.gain.to_numpy() > np.maximum(0., pad.gain.to_numpy()))
        extend = favorable.sum() >= 3 and tl["wins"] > tl["losses"]
        row, = reg[reg.arm == arm].itertuples()
        multi = row.gain > 0. and row.remove_best > 0. and row.delta_r2 >= 0. and row.wins > row.losses
        candidates.append(dict(arm=arm, favorable=int(favorable.sum()), repeat_classification=bool(extend),
                               multiview_regression=bool(multi)))
    return dict(decisions=candidates)


# ---- A common denominator within each table, including the sign and same-width controls
def main() -> None:
    """Run all checks before publishing aggregate and individual results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Invalid output")
    receipts = _receipts()
    families = []
    for real, rows in [(False, _categorical("qcov", 3)), (True, _continuous("rcov1"))]:
        families.append(_comparisons(pd.DataFrame(rows), real, primary="cov", names=BASE[1:], controls=CONTROLS))
    pairs = pd.concat(families, ignore_index=True)
    keys = ["family", "suite", "dataset", "trial"]
    if (not pairs.groupby(KEYS).size().eq(3).all() or pairs.duplicated([*KEYS, "trial"]).any()
            or set(pairs[keys].itertuples(index=False, name=None))
            != set(receipts[keys].itertuples(index=False, name=None))):
        raise ValueError("Missing task")
    base = pairs.drop(columns=["trial", "repeat"]).groupby(KEYS, as_index=False).mean(numeric_only=True)
    tables, trials = (_changes(item, "cov", CONTROLS) for item in (base, pairs))
    summary = _aggregate(tables)
    decision = _advance(summary)
    dest = ROOT / args.out
    dest.mkdir(exist_ok=False)
    output = dict(summary=summary, stability=_aggregate(trials, False), receipts=receipts, tables=tables, trials=trials)
    for label, frame in output.items():
        frame.to_csv(dest / f"{label}.csv", index=False, float_format="%.17g", lineterminator="\n")
    decision.update(receipts=len(receipts), draws=912, script=file_hash(Path(__file__)),
                    artifacts={path.name: file_hash(path) for path in sorted(dest.glob("*.csv"))})
    (dest / "manifest.json").write_text(json.dumps(decision, sort_keys=True, indent=2)+"\n")
    print(decision)


if __name__ == "__main__":
    main()
