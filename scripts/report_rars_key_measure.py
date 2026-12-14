"""Audit key mass coordinates in both frozen tasks on A800.

    python scripts/report_rars_key_measure.py --out uj_kbal
    python scripts/report_rars_key_measure.py --out uj_kbal_repeat --repeat --reg rkbal2
"""

from __future__ import annotations

import argparse
import hashlib
import json

import pandas as pd
import torch

from _rars_key_measure import MAIN, MODES
from _rars_lab import RUNS
from _rars_reg_run import fingerprint
from report_rars_cascade import SRC, TRIAL, _classroom
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _improvement
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Count the extra calculation only, not the unchanged cold inference
def _bill(info: dict, meta: dict) -> list[dict]:
    k = (meta["n"]+3)//4
    notes = info["notes"]
    if (len(info["ids"].unique()) != k or len(info["ids"]) != k or notes["neural"] <= 0
            or set(notes["mask"]) != set(MODES)-{"old"} or len(set(notes["mask"].values())) != 1):
        raise ValueError("Changed key budget or number of attention additions")
    result = []
    for mode in MODES:
        work = notes["work"]
        name = "pooled" if mode == "pooled" else "conditional"
        measured = mode not in ("base_zero", "zero", "old")
        costs = [work["sketch"], work[name]] if measured else []
        stats = notes[name] if measured else {}
        if measured and (stats["lo"] <= 0. or stats["after"] > stats["before"]+1.e-6 or stats["ess"] > 1.000001):
            raise ValueError("Inconsistent representative mass")
        row = dict(meta, arm=mode, k=k, views=info["views"], neural=notes["neural"],
                   added=sum(u.get("matmul", 0) for u in costs), solve=sum(u.get("solve", 0) for u in costs),
                   bias=notes["mask"].get(mode, 0), **stats)
        result.append(row)
    return result


def _classify(n: int) -> tuple[list[dict], list[dict]]:
    costs, records = [], _categorical("qkbal", n)
    for i in range(n):
        run = "qkbal"+("b" if i >= 3 else "")+str(i%3+1)
        for j, row in _classroom(run).items():
            labels = {k.removeprefix(SRC+"/"): v for k, v in row["scores"].items() if k.startswith(SRC+"/")}
            item = torch.load(RUNS / run / f"{j}.pt", map_location="cpu", weights_only=True)
            if any(item[k] != row[k] for k in ("key", "trial", "seed")):
                raise ValueError("Mismatched calibration")
            unit = dict(family="classification", study="qkbal", protocol="internal", repeat=i+1,
                        **{k: row[k] for k in ("suite", "dataset", "trial", "n", "c")})
            costs.extend(_bill(item, unit))
            for arm in MODES:
                if any(labels[key+"/"+arm] != labels[key+"/old"] for key in ("late", "shallow", "fixed_write")):
                    raise ValueError("Output changed")
                all_arms = {"vs_zero": ("60/"+arm, "60/zero"),
                            "vs_base_zero": ("60/"+arm, "60/base_zero"),
                            "vs_base_balanced": ("60/"+arm, "60/base_balanced"),
                            "vs_zero_unfused": ("only/"+arm, "only/zero"),
                            "output_write": ("fixed_write/"+arm, "late/"+arm),
                            "shallow": ("shallow/"+arm, "shallow/old"),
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
                if any(x[key+"/"+arm] != x[key+"/old"] for key in ("late", "output", "shallow", "output1")):
                    raise ValueError("Output changed")
                checks = {
                    "vs_zero": ("on/"+arm, "on/zero"), "vs_base_zero": ("on/"+arm, "on/base_zero"),
                    "vs_base_balanced": ("on/"+arm, "on/base_balanced"),
                    "vs_zero_unfused": ("only/"+arm, "only/zero"),
                    "fixed_vs_zero": ("fixed/"+arm, "fixed/zero"),
                    "fixed_vs_base_zero": ("fixed/"+arm, "fixed/base_zero"),
                    "fixed_vs_base_balanced": ("fixed/"+arm, "fixed/base_balanced"),
                    "vs_locked": ("on/"+arm, "on/old"), "output_only": ("output1/"+arm, "on/old"),
                    "injection_only": ("write1/"+arm, "on/old"),
                    "fixed_vs_locked": ("fixed/"+arm, "fixed/old"),
                    "fixed_output": ("output/"+arm, "fixed/old"), "fixed_input": ("write/"+arm, "fixed/old"),
                    "unfused_vs_locked": ("only/"+arm, "only/old"), "shallow": ("shallow/"+arm, "shallow/old"),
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
            for compare in ("vs_locked", "vs_zero"):
                if study == "qkbal":
                    p = part[part.band == "talent"].set_index(["contrast", "metric"])
                    win = p.loc[(compare, "accuracy"), :]
                    check = (win.gain > 0 and win.wins > win.losses and p.loc[(compare, "logloss"), "gain"] > 0
                             and p.loc[("write", "accuracy"), "gain"] > 0
                             and p.loc[("vs_base_zero", "accuracy"), "gain"] > 0)
                else:
                    p = part[part.band == "all"].set_index("contrast")
                    win = p.loc[compare, :]
                    write = "write_w0"
                    check = (win.gain > 0 and win.wins > win.losses and win.remove_best > 0 and win.delta_r2 >= 0
                             and p.loc[write, "gain"] > 0 and p.loc["fixed_"+compare, "gain"] > 0
                             and p.loc["fixed_vs_base_zero", "gain"] > 0)
                decisions[compare+"/"+arm] = bool(check)
            decisions["pass/"+arm] = all(decisions[s+"/"+arm] for s in ("vs_locked", "vs_zero"))
        choices[study] = decisions
    return choices


def main() -> None:
    """Check paired residual interventions and matched endpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reg", default="rkbal1", choices=("rkbal1", "rkbal2"))
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Use separate output directory")
    raw, costs = _receipts(6 if args.repeat else 3, ["rkbal1"] if args.reg == "rkbal1" else ["rkbal1", "rkbal2"])
    panels = {"all": raw}
    if args.repeat:
        c = raw[raw.study == "qkbal"]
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
    files = ("_rars_key_measure.py", "study_rars_key_measure.py", "study_rars_reg_key_measure.py",
             "report_rars_key_measure.py", "report_rars_signal_trials.py")
    meta = dict(decisions=decisions, code=fingerprint(files), calibrations=len(costs),
                files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n")
    print(decisions)


if __name__ == "__main__":
    main()
