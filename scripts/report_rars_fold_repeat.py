"""Check the independently repeated query matching trial on A800.

    python scripts/report_rars_fold_repeat.py --work fold_work --out uj_folds_repeat

Read only pre-computed internal predictions with the original support IDs.
Measure stand-alone extra work separately from the many-arm interventions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from _rars_lab import RUNS
from _rars_reg_data import file_hash
from _rars_reg_run import fingerprint
from report_rars_cascade import _classroom
from report_rars_matched_folds import _changes, _checks, _comparisons
from report_rars_signal_trials import KEYS, META, _aggregate, _categorical
from study_rars_fold_work import FILES, SUFFIXES
from study_rars_reg_bank import ROOT


# ---- Account for the calibration and update only
def _charges(info: dict, row: dict, i: int, suffix: str, code: str) -> dict:
    heads = 1+int(row["c"] > 10)
    if ((info["worker"], info["index"], info["suffix"], info["views"]) != (code, i, suffix, heads)
            or any(info[k] != row[k] for k in META)):
        raise ValueError("Wrong input, training split, assignments or code")
    phases = info["bill"]
    if set(phases) != {"common", "extra"} | {f"{p}{j}" for p in ("base", "joint") for j in range(heads)}:
        raise ValueError("Missing measurement")
    result = dict(views=heads, **{key: row[key] for key in META})
    for k in ("matmul", "solve"):
        stages = {p: sum(b.get(k, 0) for name, b in phases.items() if name.startswith(p))
                  for p in ("common", "extra", "base", "joint")}
        if min(stages.values()) <= 0:
            raise ValueError("Unaccounted phase")
        stages["original"] = stages["common"] + stages["base"]
        stages["match"] = stages["common"] + stages["extra"] + stages["joint"]
        stages["added"] = stages["match"]-stages["original"]
        result.update({name+"_"+k: value for name, value in stages.items()})
    return result


def _account(work: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    costs, stats = [], []
    code = fingerprint(FILES)
    if len(list(work.glob("*.json"))) != 1428:
        raise ValueError("Missing cost files")
    for suffix in SUFFIXES:
        folder = RUNS / ("qfoldmatch"+suffix)
        for i, row in _classroom(folder.name).items():
            data = torch.load(folder / f"{i}.pt", map_location="cpu", weights_only=True)
            stats.extend(_checks(row, data, "classification", 1+(row["c"] > 10)))
            info = json.loads((work / f"{suffix}_{i}.json").read_text())
            costs.append(_charges(info, row, i, suffix, code))
    bills = pd.DataFrame(costs)
    if len(stats) != 1500 or bills.duplicated(["suite", "dataset", "trial"]).any() or len(bills) != 1428:
        raise ValueError("Missing arms or trials")
    return bills, pd.DataFrame(stats)


# ---- Each primary and control pair shares the same no-write reference
def _decision(summary: pd.DataFrame) -> dict:
    main = summary[(summary.contrast == "fixed60") & summary.band.isin(["tabarena", "talent"])]
    repeated = main[(main.period == "repeat") & main.arm.isin(["matched", "vs_swapped"])]
    tl, = repeated[(repeated.band == "talent") & (repeated.arm == "matched")].to_dict("records")
    auc, = main[(main.period == "all") & (main.metric == "auc") & (main.arm == "matched")].gain
    if len(repeated) != 8:
        raise ValueError("Missing primary metrics")
    favorable = {k: int((g.gain > 0).sum()) for k, g in repeated.groupby("arm")}
    eligible = (min(favorable.values()) >= 3 and tl["gain"] > 0. and tl["wins"] > tl["losses"] and auc > 0.)
    return dict(favorable=favorable, repeat_talent=tl["gain"], wins=tl["wins"], losses=tl["losses"],
                combined_auc=auc, advance=bool(eligible))


def main() -> None:
    """Retain the results for both groups, all tables, all contrasts and all work receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not all(k.isidentifier() for k in (args.out, args.work)):
        raise ValueError("Named destinations only")
    bills, stats = _account(ROOT / args.work)
    raw = _comparisons(pd.DataFrame(_categorical("qfoldmatch", 6)), False)
    keys = ["suite", "dataset", "trial"]
    if set(raw[keys].itertuples(index=False, name=None)) != set(bills[keys].itertuples(index=False, name=None)):
        raise ValueError("Work and score inventory mismatch")
    summary, tables, seeds = [], [], []
    for name, start, stop in (("first", 1, 3), ("repeat", 4, 6), ("all", 1, 6)):
        current = raw[raw.repeat.between(start, stop)].copy()
        if not current.groupby(KEYS).size().eq(stop-start+1).all() or current.duplicated([*KEYS, "trial"]).any():
            raise ValueError("Incomplete panel")
        by_table = current.drop(columns=["repeat", "trial"]).groupby(KEYS, as_index=False).mean(numeric_only=True)
        paired = _changes(by_table)
        summary.append(_aggregate(paired).assign(period=name))
        tables.append(paired.assign(period=name))
        if name != "all":
            seeds.append(_aggregate(_changes(current), False).assign(period=name))
    frames = dict(summary=pd.concat(summary), tables=pd.concat(tables), stability=pd.concat(seeds),
                  costs=bills, receipts=stats)
    decision = _decision(frames["summary"])
    out = ROOT / args.out
    out.mkdir(exist_ok=False)
    for label, frame in frames.items():
        frame.to_csv(out / (label+".csv"), index=False, float_format="%.17g", lineterminator="\n")
    decision.update(trials=len(bills), views=len(stats), script=file_hash(Path(__file__)), worker=fingerprint(FILES),
                    outputs={p.name: file_hash(p) for p in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(decision, sort_keys=True, indent=2)+"\n")
    print(decision)


if __name__ == "__main__":
    main()
