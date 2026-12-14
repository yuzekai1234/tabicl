"""Relate fit-side pair alignment to held-out responses in both internal panels.

    python scripts/report_rars_alignment_gain.py --out uj_alignment

Use only after the development comparison. Save coefficients even when
every candidate reaches a boundary. Equally weight the three trials.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_alignment_gain import COLUMNS, FIXED, TUNED
from _rars_lab import RUNS
from _rars_reg_data import file_hash
from report_rars_cascade import _classroom
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _continuous, _improvement
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Scalar controls use the identical natural readout for either task
CLS = "classification"
REG = "regression"
ANALYSIS = {
    "scale": ("old", "double", "shuffle", "ordinary"),
    "attenuate": ("old", "scale"), "ordinary": ("old",), "shuffle": ("old",), "frame": ("old",),
    "blend": ("old", "frame", "halfway", "blend_shuffle"), "blend_shuffle": ("old", "frame"),
    "halfway": ("old",), "double": ("old",),
}


def _effects() -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = []
    for family, raw in ((CLS, _categorical("qalign", 3)), (REG, _continuous("ralign1"))):
        frame = pd.DataFrame(raw)
        label = "write" if family == CLS else "write_w0"
        base = frame[frame.contrast.eq(label)]
        if set(base.arm) != set(FIXED+TUNED):
            raise ValueError(("Unexpected arms", family))
        pairs.append(base.assign(contrast="write"))
        index = ["suite", "dataset", "metric", "trial", "arm"]
        frozen = base.set_index(index, verify_integrity=True)
        for arm, comparisons in ANALYSIS.items():
            for control in comparisons:
                group = base[base.arm.eq(arm)].copy()
                align = group.assign(arm=control).set_index(index)
                source = frozen.loc[align.index]
                group["reference"] = source.candidate.to_numpy()
                if family == REG:
                    group["reference_r2"] = source.candidate_r2.to_numpy()
                pairs.append(group.assign(contrast="vs_"+control))
    results = pd.concat(pairs, ignore_index=True)
    by = results.drop(columns=["repeat", "trial"]).groupby(KEYS, as_index=False)
    if not by.size()["size"].eq(3).all() or results.duplicated(KEYS+["trial"]).any():
        raise ValueError("Unpaired trials")
    return _improvement(results), _improvement(by.mean(numeric_only=True))


# ---- Include each support half and the query map even when they differ
def _trace(family: str, row: dict, trace: torch.Tensor) -> list[dict]:
    if (trace.ndim != 4 or trace.shape[1:] != (3, len(TUNED), len(COLUMNS))
            or row["k"] != (row["n"]+3)//4 or not torch.isfinite(trace).all()):
        raise ValueError("Invalid coefficient trace")
    if family == REG and len(trace) != row["diagnostics"]["views"]:
        raise ValueError("Wrong number of views")
    out = []
    for view, matrix in enumerate(trace.tolist()):
        for region, part in zip(("first", "second", "query"), matrix, strict=True):
            for name, values in zip(TUNED, part, strict=True):
                c, left, old, right, achieved = values
                limit = 2. if name in ("scale", "ordinary", "shuffle") else 1.
                if (not 0. <= c <= limit or max(left, old, right) > achieved+1.e-8 or
                        (limit == 1. and abs(right-old) > 1.e-10)):
                    raise ValueError("Invalid maximum or endpoint")
                out.append(dict(family=family, suite=row["suite"], dataset=row["dataset"], trial=row["trial"], n=row["n"],
                                view=view, region=region, arm=name, lower=int(c == 0.), at_max=int(c == limit),
                                original=int(c == 1.), improvement=achieved-old, **dict(zip(COLUMNS, values, strict=True))))
    return out


def _load() -> pd.DataFrame:
    rows = []
    for name in ("qalign1", "qalign2", "qalign3"):
        for idx, row in _classroom(name).items():
            tensor = torch.load(RUNS / name / f"{idx}.pt", map_location="cpu", weights_only=True)
            rows.extend(_trace(CLS, row, tensor))
    for task, trial in schedule(["internal"]):
        record = torch.load(result_path(ROOT / "ralign1", task, trial), map_location="cpu", weights_only=True)
        if record["protocol"] != "single" or record["mode"] != "alignment" or record["trial"] != trial:
            raise ValueError("Expected single-view internal alignment")
        rows.extend(_trace(REG, record, record["similarity"]))
    data = pd.DataFrame(rows)
    if data.duplicated(["family", "suite", "dataset", "trial", "view", "arm", "region"]).any():
        raise ValueError("Duplicate objective")
    return data


def associations(trace: pd.DataFrame, tables: pd.DataFrame) -> pd.DataFrame:
    """Relate fit-side improvement against t=1 to holdout improvement against the locked method."""
    unit = ["family", "suite", "dataset", "arm"]
    frame = trace.groupby([*unit, "region"], as_index=False).mean(numeric_only=True)
    scores = tables[tables.arm.isin(TUNED) & tables.contrast.eq("vs_old")]
    joint = scores.merge(frame, on=unit, how="left", suffixes=("", "_map"))
    if joint.improvement.isna().any() or len(joint) != len(scores)*3:
        raise ValueError("Unpaired coefficient and score")
    result = []
    for (family, metric, arm, place), part in joint.groupby(["family", "metric", "arm", "region"]):
        groups = list(part.groupby("suite")) if family == CLS else [("all", part), *list(part.groupby("suite"))]
        if metric in ("accuracy", "rmse"):
            groups.extend([("long", part[part.n >= 16384]), ("small", part[part.n <= 1500])])
        for band, g in groups:
            if g.empty:
                continue
            x, y = g.improvement, g.gain
            rho = x.rank().corr(y.rank()) if x.nunique() > 1 and y.nunique() > 1 else None
            result.append(dict(family=family, metric=metric, arm=arm, region=place, band=band, tables=len(g),
                               coefficient=g.coefficient.mean(), lower=g.lower.mean(), upper=g.at_max.mean(),
                               kept=g.original.mean(), alignment=x.mean(), gain=y.mean(), spearman=rho,
                               both_up=((x > 1.e-9) & (y > 1.e-10)).sum(),
                               opposed=((x > 1.e-9) & (y < -1.e-10)).sum()))
    return pd.DataFrame(result)


def main() -> None:
    """Check every prediction and scalar receipt before producing the development summary."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Choose a fresh short name")
    draws, tables = _effects()
    trace = _load()
    corr = associations(trace, tables)
    summary, stability = _aggregate(tables), _aggregate(draws, False)
    folder = ROOT / args.out
    folder.mkdir(exist_ok=False)
    for name, frame in dict(draws=draws, tables=tables, objective=trace, associations=corr, summary=summary,
                            stability=stability).items():
        frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.17g", lineterminator="\n")
    rec = dict(script=file_hash(Path(__file__)), traces=len(trace), pairs=len(draws),
               files={f.name: file_hash(f) for f in folder.glob("*.csv")})
    (folder / "manifest.json").write_text(json.dumps(rec, sort_keys=True, indent=2)+"\n")
    print("verified", len(draws), len(tables), "coefficients", len(trace))


if __name__ == "__main__":
    main()
