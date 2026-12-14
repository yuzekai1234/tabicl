"""Score controlled reads before the row module in both frozen tasks on A800.

    python scripts/report_rars_column_depth.py --out uj_depth
    python scripts/report_rars_column_depth.py --out uj_depth_repeat --repeat --reg rdepth2
"""

from __future__ import annotations

import argparse
import hashlib
import json

import pandas as pd
import torch

from _rars_column_depth import MODES
from _rars_lab import RUNS
from _rars_reg_run import fingerprint
from report_rars_cascade import SRC, TRIAL, _classroom
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _continuous, _improvement
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Check support draws and enforce identical row, ICL and decoder work
def _costs(meta: dict, values: dict, arms: tuple[str, ...]) -> list[dict]:
    ids = values["ids"]
    if len(ids) != (meta["n"]+3)//4 or len(ids.unique()) != len(ids):
        raise ValueError("Unexpected supports")
    entries, costs = values["costs"], []
    if len(entries) % len(arms):
        raise ValueError("Incomplete set")
    views = len(entries)//len(arms)
    by_arm = {(e["view"], e["arm"]): e for e in entries}
    for j in range(views):
        locked = by_arm[j, arms[0]]
        for name in arms:
            new = by_arm[j, name]
            if any(v != new[k] for k, v in locked.items() if k != "arm" and not k.startswith("col_")):
                raise ValueError("New row or ICL compute")
            total = sum(v for k, v in new.items() if k not in ("arm", "view"))
            col = sum(v for k, v in new.items() if k.startswith("col_"))
            if not 0 < col < total:
                raise ValueError("Invalid counts")
            costs.append(dict(meta, arm=name, view=j, neural=total, column=col, k=len(ids)))
    return costs


def _receipts(n: int, panels: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    costs, records = [], _categorical("qdepth", n)
    arms = ("old", *MODES[1:])
    for i in range(n):
        suffix = ("b" if i >= 3 else "")+str(i%3+1)
        run = "qdepth"+suffix
        for index, row in _classroom(run).items():
            labels = {k.removeprefix(SRC+"/"): v for k, v in row["scores"].items() if k.startswith(SRC+"/")}
            obj = torch.load(RUNS / run / f"{index}.pt", map_location="cpu", weights_only=True)
            if any(obj[k] != row[k] for k in ("key", "trial", "seed")):
                raise ValueError("Mismatched classification output")
            unit = dict(family="classification", study="qdepth", protocol="internal", repeat=i+1,
                        **{k: row[k] for k in ("suite", "dataset", "trial", "n", "c")})
            costs.extend(_costs(unit, obj, arms))
            metrics = [("accuracy", 0, 100.)]
            if row["suite"] == "tabarena" and row["c"] == 2:
                metrics.append(("auc", 2, 1.))
            if row["suite"] == "talent":
                metrics.append(("logloss", 1, 1.))
            for arm in arms:
                pairs = {"vs_raw": ("raw/"+arm, "raw/old"), "vs_repeat": ("60/"+arm, "60/repeat"),
                         "write_alone": ("only/"+arm, "prior/"+arm), "prior": ("prior/"+arm, "raw/"+arm)}
                for name, j, scale in metrics:
                    tests = pairs.copy()
                    if name == "logloss" and row["suite"] == "talent":
                        tests.update(vs_locked=("60/"+arm, "60/old"), write=("60/"+arm, "late/"+arm),
                                     readout=("late/"+arm, "late/old"),
                                     unfused_vs_locked=("only/"+arm, "only/old"))
                    for key, (a, b) in tests.items():
                        records.append(dict(unit, metric=name, arm=arm, contrast=key,
                                            reference=labels[b][j]*scale, candidate=labels[a][j]*scale))
                if row["suite"] == "tabarena" and row["c"] != 2:
                    for key, (a, b) in pairs.items():
                        records.append(dict(unit, metric="logloss", arm=arm, contrast=key,
                                            reference=labels[b][1], candidate=labels[a][1]))
    for tag in panels:
        records.extend(_continuous(tag))
        for task, trial in schedule(["internal"]):
            obj = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
            x = obj["scores"]
            meta = dict(family="regression", study=tag, protocol=obj["protocol"], suite=task.suite, dataset=task.name,
                        n=obj["n"], c=0, repeat=TRIAL.index(trial)+1, trial=trial)
            names = ("locked", *MODES[1:])
            costs.extend(_costs(meta, obj, names))
            for arm in names:
                decisions = {"fixed_vs_locked": ("base_off/"+arm, "off/locked"),
                             "fixed1_vs_locked": ("base_on/"+arm, "on/locked"),
                             "no_write": ("base_late/"+arm, "late/locked"),
                             "write_alone": ("only_on/"+arm, "only_off/"+arm),
                             "unfused_vs_locked": ("only_on/"+arm, "only_on/locked"),
                             "vs_raw": ("only_off/"+arm, "only_off/locked"),
                             "vs_repeat": ("on/"+arm, "on/repeat")}
                for pair, (a, b) in decisions.items():
                    records.append(dict(meta, metric="rmse", contrast=pair, arm=arm, reference=x[b]["rmse"],
                                        candidate=x[a]["rmse"], reference_r2=x[b]["r2"], candidate_r2=x[a]["r2"]))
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
        for arm in ("all", "first", "last"):
            part = frame[frame.arm == arm]
            if study == "qdepth":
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
    """Keep every level of column intervention, including the duplicated reference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reg", default="rdepth1", choices=("rdepth1", "rdepth2"))
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Use separate output directory")
    raw, costs = _receipts(6 if args.repeat else 3, ["rdepth1"] if args.reg == "rdepth1" else ["rdepth1", "rdepth2"])
    panels = {"all": raw}
    if args.repeat:
        c = raw[raw.study == "qdepth"]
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
    files = ("_rars_column_depth.py", "study_rars_column_depth.py", "study_rars_reg_column_depth.py",
             "report_rars_column_depth.py", "report_rars_signal_trials.py")
    meta = dict(decisions=decisions, code=fingerprint(files), views=len(costs)//len(MODES),
                files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n")
    print(decisions)


if __name__ == "__main__":
    main()
