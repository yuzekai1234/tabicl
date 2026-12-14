"""Audit calibration in a subset of selected rows in both frozen tasks on A800.

    python scripts/report_rars_inner_context.py --out uj_inner
    python scripts/report_rars_inner_context.py --out uj_inner_repeat --repeat --reg rinner2
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from _rars_inner_context import MAIN, MODES, Setting, partition, policies
from _rars_lab import RUNS
from _rars_reg_run import fingerprint
from report_rars_cascade import SRC, TRIAL, _classroom
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _improvement
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Candidate-specific cost of the calibration subcontext only
def _bill(info: dict, meta: dict) -> list[dict]:
    k = (meta["n"]+3)//4
    a = info["receipt"]
    if (len(info["ids"].unique()) != k or len(info["ids"]) != k or a["k"] != k or info["original"] <= 0
            or not all(np.array_equal(a[name].numpy(), block) for name, block in
                       zip(("fit", "hold"), partition(k), strict=True))):
        raise ValueError("Inconsistent supports")
    paid = len(a["fit"]) >= 4
    if paid:
        real, placebo = [np.array(v) for v in a["loss"]]
        plans = policies(real, placebo, k)
    else:
        plans = {name: Setting() for name in MODES}
    rows, work = [], a["work"]
    for name, plan in plans.items():
        expected = a["options"][name]
        if abs(expected["dose"]-plan.dose)+abs(expected["shift"]-plan.shift) > 1.e-12:
            raise ValueError("Unreproducible calibration")
        count = (0 if name == "old" or not paid else 1 if name in ("written", "native") else 3)
        neural = work["prefix"]+count*work["suffix"] if count else 0
        blocks = [v for g, v in work.items() if g == "calibration" or g == "decode"
                  or (g.startswith("write") and name != "native")]
        extra, solve = (sum(v.get(key, 0) for v in blocks) if count else 0 for key in ("matmul", "solve"))
        rows.append(dict(meta, k=k, views=info["views"], fit=len(a["fit"]), hold=len(a["hold"]), arm=name,
                         dose=plan.dose, shift=plan.shift, passes=count, neural=neural, extra=extra, solve=solve,
                         added=neural+extra, original=info["original"], full=info.get("full", 0)))
    return rows


def _classify(n: int) -> tuple[list[dict], list[dict]]:
    costs, records = [], _categorical("qinner", n)
    for i in range(n):
        run = "qinner"+("b" if i >= 3 else "")+str(i%3+1)
        for j, row in _classroom(run).items():
            labels = {k.removeprefix(SRC+"/"): v for k, v in row["scores"].items() if k.startswith(SRC+"/")}
            item = torch.load(RUNS / run / f"{j}.pt", map_location="cpu", weights_only=True)
            if any(item[k] != row[k] for k in ("key", "trial", "seed")):
                raise ValueError("Mismatched calibration")
            unit = dict(family="classification", study="qinner", protocol="internal", repeat=i+1,
                        **{k: row[k] for k in ("suite", "dataset", "trial", "n", "c")})
            costs.extend(_bill(item, unit))
            for arm in MODES:
                all_arms = {"output_write": ("fixed_write/"+arm, "late/"+arm),
                            "no_output_write": ("only/"+arm, "only/off"),
                            "after_output": ("60/"+arm, "fixed_write/"+arm)}
                extras = {"vs_locked": ("60/"+arm, "60/old"),
                          "write": ("60/"+arm, "late/"+arm),
                          "unfused_vs_locked": ("only/"+arm, "only/old"),
                          "output_only": ("fixed_write/"+arm, "60/old"),
                          "injection_only": ("fixed_output/"+arm, "60/old"),
                          "readout": ("late/"+arm, "late/old")}
                for name, (left, right) in {**all_arms, **extras}.items():
                    metrics = [("accuracy", 0, 100.)] if name in all_arms else []
                    if row["suite"] == "talent":
                        metrics.append(("logloss", 1, 1.))
                    elif name in all_arms:
                        metrics.append(("auc", 2, 1.) if row["c"] == 2 else ("logloss", 1, 1.))
                    for metric, ix, scale in metrics:
                        records.append(dict(unit, metric=metric, arm=arm, contrast=name,
                                            reference=labels[right][ix]*scale, candidate=labels[left][ix]*scale))
    return costs, records


def _receipts(n: int, panels: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    costs, records = _classify(n)
    for tag in panels:
        for task, trial in schedule(["internal"]):
            item = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
            unit = dict(family="regression", study=tag, protocol=item["protocol"], suite=task.suite,
                        dataset=task.name, n=item["n"], c=0, repeat=TRIAL.index(trial)+1, trial=trial)
            costs.extend(_bill(item, unit))
            x = item["scores"]
            old = "rf03" if item["protocol"] == "paper" else "rf04"
            ref = torch.load(result_path(ROOT / old, task, trial), map_location="cpu", weights_only=True)["scores"]
            for left, right in (("late", "late"), ("fixed", "off"), ("matched", "matched"), ("on", "on")):
                if x[left+"/old"] != ref[right+"/unit_floor128"]:
                    raise ValueError("Regressor anchor")
            for arm in MODES:
                checks = {
                    "vs_locked": ("on/"+arm, "on/old"), "output_only": ("output1/"+arm, "on/old"),
                    "injection_only": ("write1/"+arm, "on/old"),
                    "fixed_vs_locked": ("fixed/"+arm, "fixed/old"),
                    "fixed_output": ("output/"+arm, "fixed/old"), "fixed_input": ("write/"+arm, "fixed/old"),
                    "unfused_vs_locked": ("only/"+arm, "only/old"),
                    "readout": ("late/"+arm, "late/old"), "write_w0": ("fixed/"+arm, "late/"+arm),
                    "write_w1": ("on/"+arm, "matched/"+arm), "output_write": ("output/"+arm, "late/"+arm),
                    "output_write1": ("output1/"+arm, "late1/"+arm),
                    "no_output_write": ("only/"+arm, "only/off"), "after_output": ("fixed/"+arm, "output/"+arm),
                }
                for key, (left, right) in checks.items():
                    records.append(dict(unit, metric="rmse", arm=arm, contrast=key, reference=x[right]["rmse"],
                                        reference_r2=x[right]["r2"], candidate=x[left]["rmse"],
                                        candidate_r2=x[left]["r2"]))
    data = pd.DataFrame(records)
    if data.duplicated(KEYS+["repeat"]).any() or len(costs) != (238*n+198*len(panels))*len(MODES):
        raise ValueError("Incomplete calibration records")
    for family, size in (("classification", n), ("regression", 3)):
        if not data[data.family == family].groupby(KEYS).size().eq(size).all():
            raise ValueError("Panel with missing observations")
    return data, pd.DataFrame(costs)


def _select(summary: pd.DataFrame) -> dict:
    choices = {}
    for study, frame in summary.groupby("study"):
        decisions = {}
        for arm in MAIN:
            part = frame[frame.arm == arm]
            if study == "qinner":
                p = part[part.band == "talent"].set_index(["contrast", "metric"])
                win = p.loc[("vs_locked", "accuracy"), :]
                check = (win.gain > 0 and win.wins > win.losses and p.loc[("vs_locked", "logloss"), "gain"] > 0
                         and p.loc[("write", "accuracy"), "gain"] > 0)
            else:
                p = part[part.band == "all"].set_index("contrast")
                win = p.loc["vs_locked", :]
                check = (win.gain > 0 and win.wins > win.losses and win.remove_best > 0 and win.delta_r2 >= 0
                         and p.loc["write_w0", "gain"] > 0)
            decisions[arm] = bool(check)
        choices[study] = decisions
    return choices


def main() -> None:
    """Check paired residual interventions and matched endpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reg", default="rinner1", choices=("rinner1", "rinner2"))
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Use separate output directory")
    raw, costs = _receipts(6 if args.repeat else 3, ["rinner1"] if args.reg == "rinner1" else ["rinner1", "rinner2"])
    panels = {"all": raw}
    if args.repeat:
        c = raw[raw.study == "qinner"]
        panels.update(first=c[c.repeat <= 3], repeat=c[c.repeat > 3])
    decisions, data = {}, []
    for period, part in panels.items():
        group = part.drop(columns=["trial", "repeat"]).groupby(KEYS, as_index=False).mean(numeric_only=True)
        tables = _improvement(group)
        summary = _aggregate(tables)
        decisions[period] = _select(summary)
        data.append(tuple(df.assign(period=period) for df in (summary, tables, _aggregate(_improvement(part), False))))
    frames = {key: pd.concat(groups, ignore_index=True) for key, groups in
              zip(("summary", "tables", "stability"), zip(*data, strict=True), strict=True)}
    frames.update(costs=costs, trials=_improvement(raw))
    out = ROOT / args.out
    out.mkdir(exist_ok=False)
    for key, df in frames.items():
        df.to_csv(out / (key+".csv"), index=False, lineterminator="\n", float_format="%.17g")
    files = ("_rars_inner_context.py", "study_rars_inner_context.py", "study_rars_reg_inner_context.py",
             "report_rars_inner_context.py", "report_rars_signal_trials.py")
    meta = dict(decisions=decisions, code=fingerprint(files), calibrations=len(costs),
                files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n")
    print(decisions)


if __name__ == "__main__":
    main()
