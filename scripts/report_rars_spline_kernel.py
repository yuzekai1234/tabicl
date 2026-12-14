"""Audit rank spline kernel calibration in both frozen tasks on A800.

    python scripts/report_rars_spline_kernel.py --out uj_splk
    python scripts/report_rars_spline_kernel.py --out uj_splk_repeat --repeat --reg rsplk2
"""

from __future__ import annotations

import argparse
import hashlib
import json

import pandas as pd
import torch

from _rars_spline_kernel import MAIN, MODES
from _rars_lab import RUNS
from _rars_reg_run import fingerprint
from report_rars_cascade import SRC, TRIAL, _classroom
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _improvement
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Count the extra calculation only, not the unchanged cold inference
def _bill(info: dict, meta: dict) -> list[dict]:
    k = (meta["n"]+3)//4
    notes = info["notes"]
    reference = notes["work"]
    if (len(info["ids"].unique()) != k or len(info["ids"]) != k
            or len(reference) != (5 if meta["family"] == "classification" else 2)):
        raise ValueError("Inconsistent supports or reference blocks")
    result = []
    for mode in MODES:
        local, common = [], []
        if mode not in ("duplicate", "old"):
            key = "mixed" if mode == "replace" else mode
            for fit in reference:
                local.extend([fit.get("design", {}), fit["columns"], fit[key]])
            if sum(r.get("matmul", 0) for r in local) <= 0:
                raise ValueError("Unmetered additional observation")
        cal = notes["calibration"]
        row = dict(meta, arm=mode, k=k, views=info["views"], neural=notes["neural"],
                   coefficient=notes.get("weights", {}).get(mode))
        for label, costs in (("metric", common), ("local", local), ("cal", [cal[mode]])):
            row[label] = sum(z.get("matmul", 0) for z in costs)
            row[label+"_solve"] = sum(z.get("solve", 0)+z.get("triangular", 0)+z.get("eig_est", 0) for z in costs)
        if mode not in ("duplicate", "old"):
            row["penalties"] = "|".join(str(u[key]["penalty"]) for u in reference)
            row["groups"] = "|".join(str(u["groups"]) for u in reference)
        row["added"] = row["local"]+row["cal"]-cal["old"]["matmul"]
        row["repeated"] = row["added"]+row["metric"]
        if row["neural"] <= 0:
            raise ValueError("Missing denominator")
        result.append(row)
    return result


def _classify(n: int) -> tuple[list[dict], list[dict]]:
    costs, records = [], _categorical("qsplk", n)
    for i in range(n):
        run = "qsplk"+("b" if i >= 3 else "")+str(i%3+1)
        for j, row in _classroom(run).items():
            labels = {k.removeprefix(SRC+"/"): v for k, v in row["scores"].items() if k.startswith(SRC+"/")}
            item = torch.load(RUNS / run / f"{j}.pt", map_location="cpu", weights_only=True)
            if any(item[k] != row[k] for k in ("key", "trial", "seed")):
                raise ValueError("Mismatched calibration")
            unit = dict(family="classification", study="qsplk", protocol="internal", repeat=i+1,
                        **{k: row[k] for k in ("suite", "dataset", "trial", "n", "c")})
            costs.extend(_bill(item, unit))
            for arm in MODES:
                all_arms = {"output_write": ("fixed_write/"+arm, "late/"+arm),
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
                checks = {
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
            for compare, effect in (("vs_locked", "write"),):
                if study == "qsplk":
                    p = part[part.band == "talent"].set_index(["contrast", "metric"])
                    win = p.loc[(compare, "accuracy"), :]
                    check = (win.gain > 0 and win.wins > win.losses and p.loc[(compare, "logloss"), "gain"] > 0
                             and p.loc[(effect, "accuracy"), "gain"] > 0)
                else:
                    p = part[part.band == "all"].set_index("contrast")
                    win = p.loc[compare, :]
                    write = "write_w0" if effect == "write" else effect
                    check = (win.gain > 0 and win.wins > win.losses and win.remove_best > 0 and win.delta_r2 >= 0
                             and p.loc[write, "gain"] > 0)
                decisions[compare+"/"+arm] = bool(check)
        choices[study] = decisions
    return choices


def main() -> None:
    """Check paired residual interventions and matched endpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reg", default="rsplk1", choices=("rsplk1", "rsplk2"))
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Use separate output directory")
    raw, costs = _receipts(6 if args.repeat else 3, ["rsplk1"] if args.reg == "rsplk1" else ["rsplk1", "rsplk2"])
    panels = {"all": raw}
    if args.repeat:
        c = raw[raw.study == "qsplk"]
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
    files = ("_rars_spline_kernel.py", "study_rars_spline_kernel.py", "study_rars_reg_spline_kernel.py",
             "report_rars_spline_kernel.py", "report_rars_signal_trials.py")
    advance = {}
    for family, studies in (("classification", ("qsplk",)), ("regression", ("rsplk1", "rsplk2"))):
        advance[family] = None
        for arm in MAIN:
            key = "vs_locked/"+arm
            if not all(decisions["all"].get(s, {}).get(key, False) for s in studies):
                continue
            if family == "classification":
                if not args.repeat or not all(decisions[p]["qsplk"][key] for p in ("first", "repeat")):
                    continue
                result = frames["summary"]
                auc = result.loc[(result.period == "all") & (result.study == "qsplk")
                                 & (result.metric == "auc") & (result.band == "tabarena")
                                 & (result.arm == arm) & (result.contrast == "vs_locked"), "gain"]
                if len(auc) != 1 or auc.item() <= 0.:
                    continue
            advance[family] = arm
            break
    meta = dict(decisions=decisions, advance=advance, code=fingerprint(files), calibrations=len(costs),
                files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n")
    print(decisions)


if __name__ == "__main__":
    main()
