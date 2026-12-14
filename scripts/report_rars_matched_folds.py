"""Does the original query update match both groups of cross-fitted support positions?

    python scripts/report_rars_matched_folds.py --out uj_folds

Combine three paired training splits per table. Every regression comparison
uses the original RMSE for that same table and donor as its denominator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_lab import RUNS
from _rars_matched_folds import BASE, CLASS_ONLY, STATS
from _rars_reg_data import file_hash
from report_rars_cascade import _classroom
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _continuous, _improvement
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Require a non-increasing fixed objective on every non-degenerate view
def _checks(row: dict, trace: torch.Tensor, family: str, views: int) -> list[dict]:
    if (row["k"] != (row["n"]+3)//4 or views < 1 or trace.shape != (views, len(STATS))
            or trace.dtype != torch.float64 or not torch.isfinite(trace).all()):
        raise ValueError("Missing matching record")
    result = []
    for j, obs in enumerate(trace.tolist()):
        values = dict(zip(STATS, obs, strict=True))
        active = values["mismatch"] > 1.e-9*values["gamma"]*values["norm"]
        if (values["support"] != 0. or values["gamma"] <= 0. or values["equation"] > 1.e-5 or
                (active and not -1.e-6 <= values["objective"] <= min(1., values["exchange"], values["pooled"])+1.e-6)):
            raise ValueError("Unmatched support, nonoptimal query or unstable solve")
        result.append(dict(family=family, suite=row["suite"], dataset=row["dataset"], trial=row["trial"],
                           n=row["n"], k=row["k"], q=row["q"], view=j, active=int(active), **values))
    return result


def _receipts() -> pd.DataFrame:
    outputs = []
    for i in (1, 2, 3):
        folder = RUNS / f"qfoldmatch{i}"
        for row in _classroom(folder.name).values():
            data = torch.load(folder / f"{row['id']}.pt", map_location="cpu", weights_only=True)
            outputs.extend(_checks(row, data, "classification", 1+(row["c"] > 10)))
    for task, trial in schedule(["internal"]):
        row = torch.load(result_path(ROOT / "rfoldmatch1", task, trial), map_location="cpu", weights_only=True)
        if row["protocol"] != "single" or row["mode"] != "foldmatch":
            raise ValueError("Unexpected regression panel")
        outputs.extend(_checks(row, row["similarity"], "regression", row["diagnostics"]["views"]))
    table = pd.DataFrame(outputs)
    keys = ["family", "suite", "dataset", "trial"]
    if len(table[keys].drop_duplicates()) != 912 or table.duplicated([*keys, "view"]).any():
        raise ValueError("Incomplete receipt grid")
    return table


# ---- Reuse native probabilities and per-query donor weights. Never pool across donors.
CONTROLS = ("average", "swapped", "pooled", "weighted", "length")


def _comparisons(
    raw: pd.DataFrame, real: bool, *, primary: str = "matched", names: tuple | None = None, controls: tuple = CONTROLS,
) -> pd.DataFrame:
    modes = {"write_w0": "fixed0", "write_w1": "fixed1"} if real else {"write": "fixed60"}
    modes["unfused_vs_locked"] = "unfused"
    if names is None:
        names = BASE if real else BASE+CLASS_ONLY
    if primary not in names or "old" not in names or not set(controls).issubset(names):
        raise ValueError("Missing primary, anchor or control")
    index = [s for s in KEYS if s not in ("arm", "contrast")]+["repeat", "trial"]
    columns = ("candidate", "candidate_r2") if real else ("candidate",)
    result = []
    for source, tag in modes.items():
        rows = raw[raw.contrast.eq(source)]
        if set(rows.arm) != set(names) or not rows.groupby(index).size().eq(len(names)).all():
            raise ValueError("Incomplete readout")
        control = rows.set_index([*index, "arm"], verify_integrity=True).sort_index()
        old = control.xs("old", level="arm")
        references = [name.replace("candidate", "reference") for name in columns]
        if any(not control.xs(arm, level="arm")[references].equals(old[references]) for arm in names):
            raise ValueError("Changed no-write reference")
        pairs = {name: (name, "old") for name in names if name != "old"}
        for name in controls:
            pairs["vs_"+name] = (primary, name)
        if tag != "unfused":
            pairs["write"] = ("old", None)
            pairs[primary+"_write"] = (primary, None)
        for label, (a, b) in pairs.items():
            current = control.xs(a, level="arm").copy()
            if b:
                other = control.xs(b, level="arm")
                for col, ref in zip(columns, references, strict=True):
                    current[ref] = other[col]
            current["arm"], current["contrast"], current["original"] = label, tag, old.candidate
            result.append(current.reset_index())
    return pd.concat(result, ignore_index=True)


def _changes(frame: pd.DataFrame, primary: str = "matched", controls: tuple = CONTROLS) -> pd.DataFrame:
    data = _improvement(frame)
    mask = data.metric.eq("rmse")
    if mask.any():
        reg = data[mask]
        if (reg.original <= 0.).any():
            raise ValueError("Need positive original denominator")
        data.loc[mask, "gain"] = 100.*(reg.reference-reg.candidate)/reg.original
    keys = [s for s in KEYS if s != "arm"]+(["trial"] if "trial" in data else [])
    scores = data.pivot(index=keys, columns="arm", values="gain")
    for key in controls:
        if not np.allclose(scores[primary]-scores[key], scores["vs_"+key], rtol=0., atol=1.e-10):
            raise ValueError(("Reference mismatch", key))
    fused = scores[scores.index.get_level_values("contrast") != "unfused"]
    if not np.allclose(fused[primary+"_write"]-fused.write, fused[primary], rtol=0., atol=1.e-10):
        raise ValueError("Donor changed")
    return data


def _advance(summary: pd.DataFrame) -> dict:
    group = summary[summary.arm.isin(["matched", "vs_swapped"])]
    cls = group[group.band.isin(["tabarena", "talent"]) & (group.contrast == "fixed60")]
    if len(cls) != 8:
        raise ValueError("Incomplete classification results")
    tl, = cls[(cls.arm == "matched") & (cls.band == "talent")].to_dict("records")
    n = {name: int((x.gain > 0.).sum()) for name, x in cls.groupby("arm")}
    extend = min(n.values()) >= 3 and tl["gain"] > 0. and tl["wins"] > tl["losses"]
    real = group[(group.band == "all") & (group.contrast == "fixed0")].set_index("arm")
    row = real.loc["matched"]
    allow = (real.at["vs_swapped", "gain"] > 0. and row.gain > 0. and row.remove_best > 0.
             and row.wins > row.losses and row.delta_r2 >= 0.)
    return dict(favorable=n, repeat_classification=bool(extend), multiview_regression=bool(allow))


# ---- Every receipt is traceable to the scores for the corresponding seed
def main() -> None:
    """Form fixed-denominator contrasts and retain unsuccessful treatments too."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Invalid output")
    receipts = _receipts()
    a = _comparisons(pd.DataFrame(_categorical("qfoldmatch", 3)), False)
    b = _comparisons(pd.DataFrame(_continuous("rfoldmatch1")), True)
    pairs = pd.concat((a, b), ignore_index=True)
    keys = ["family", "suite", "dataset", "trial"]
    if (not pairs.groupby(KEYS).size().eq(3).all() or pairs.duplicated([*KEYS, "trial"]).any()
            or set(pairs[keys].itertuples(index=False, name=None))
            != set(receipts[keys].itertuples(index=False, name=None))):
        raise ValueError("Missing task")
    tables = _changes(pairs.drop(columns=["trial", "repeat"]).groupby(KEYS, as_index=False).mean(numeric_only=True))
    trials = _changes(pairs)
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
