"""Evaluate residuals estimated on paired representations in both frozen tasks on A800.

    python scripts/report_rars_unlabeled.py --out uj_self
    python scripts/report_rars_unlabeled.py --out uj_self_repeat --repeat --reg rself2
"""

from __future__ import annotations

import argparse
import hashlib
import json

import pandas as pd
import torch

from _rars_unlabeled import MAIN, MODES
from _rars_lab import RUNS
from _rars_reg_run import fingerprint
from report_rars_cascade import SRC, TRIAL, _classroom
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _continuous, _improvement
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- No additional encoder label input or ICL in the read-back
def _bill(info: dict, meta: dict) -> list[dict]:
    result = []
    for j, (r, d) in enumerate(zip(info["records"], info["costs"], strict=True)):
        count = {s: sum(v for k, v in d.items() if k.startswith(s+"_")) for s in ("col", "row", "icl")}
        if min(count["col"], count["row"]) <= 0 or count["icl"] or d["decoder"] or d["col_label"]:
            raise ValueError("Additional supervision at the row or ICL stage")
        if not (len(info["ids"]) == (meta["n"]+3)//4 and len(info["ids"].unique()) == len(info["ids"])):
            raise ValueError("Budget")
        result.append(dict(meta, view=j, k=len(info["ids"]), **r, **count))
    return result


def _receipts(n: int, panels: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    costs, records = [], _categorical("qself", n)
    for i in range(n):
        run = "qself"+("b" if i >= 3 else "")+str(i%3+1)
        for j, row in _classroom(run).items():
            labels = {k.removeprefix(SRC+"/"): v for k, v in row["scores"].items() if k.startswith(SRC+"/")}
            obj = torch.load(RUNS / run / f"{j}.pt", map_location="cpu", weights_only=True)
            if any(obj[k] != row[k] for k in ("key", "trial", "seed")):
                raise ValueError("Mismatched intervention")
            unit = dict(family="classification", study="qself", protocol="internal", repeat=i+1,
                        **{k: row[k] for k in ("suite", "dataset", "trial", "n", "c")})
            costs.extend(_bill(obj, unit))
            if unit["suite"] == "talent":
                for arm in MODES:
                    for key, left, right in (("vs_locked", "60/"+arm, "60/old"),
                                             ("write", "60/"+arm, "60/off"),
                                             ("unfused_vs_locked", "only/"+arm, "only/old")):
                        records.append(dict(unit, metric="logloss", arm=arm, contrast=key,
                                            reference=labels[right][1], candidate=labels[left][1]))
    for tag in panels:
        records.extend(_continuous(tag))
        for task, trial in schedule(["internal"]):
            obj = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
            meta = dict(family="regression", study=tag, protocol=obj["protocol"], suite=task.suite, dataset=task.name,
                        n=obj["n"], c=0, repeat=TRIAL.index(trial)+1, trial=trial)
            costs.extend(_bill(obj, meta))
    data = pd.DataFrame(records)
    if data.duplicated(KEYS+["repeat"]).any():
        raise ValueError("Duplicate observations")
    for family, size in (("classification", n), ("regression", 3)):
        if not data[data.family == family].groupby(KEYS).size().eq(size).all():
            raise ValueError("Panel with missing observations")
    return data, pd.DataFrame(costs)


# ---- Compare training gains before investing in a second panel
def _select(summary: pd.DataFrame) -> dict:
    choices = {}
    for study, frame in summary.groupby("study"):
        decisions = {}
        for arm in MAIN:
            part = frame[frame.arm == arm]
            if study == "qself":
                p = part[part.band == "talent"].set_index(["contrast", "metric"])
                win = p.loc[("vs_locked", "accuracy"), :]
                check = (win.gain > 0 and win.wins > win.losses and p.loc[("vs_locked", "logloss"), "gain"] > 0
                         and p.loc[("write", "accuracy"), "gain"] > 0)
            else:
                p = part[part.band == "all"].set_index("contrast")
                win = p.loc["fixed_vs_locked", :]
                check = (win.gain > 0 and win.wins > win.losses and win.remove_best > 0 and win.delta_r2 >= 0
                         and p.loc["vs_locked", "gain"] > 0)
            decisions[arm] = bool(check)
        choices[study] = decisions
    return choices


def main() -> None:
    """Check paired residual interventions and matched endpoints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reg", default="rself1", choices=("rself1", "rself2"))
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Use separate output directory")
    raw, costs = _receipts(6 if args.repeat else 3, ["rself1"] if args.reg == "rself1" else ["rself1", "rself2"])
    panels = {"all": raw}
    if args.repeat:
        c = raw[raw.study == "qself"]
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
    files = ("_rars_unlabeled.py", "study_rars_unlabeled.py", "study_rars_reg_unlabeled.py",
             "report_rars_unlabeled.py", "report_rars_signal_trials.py")
    meta = dict(decisions=decisions, code=fingerprint(files), views=len(costs),
                files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n")
    print(decisions)


if __name__ == "__main__":
    main()
