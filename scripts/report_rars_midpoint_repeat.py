"""Hold the extra key coordinates fixed across training-only repeats.

    python scripts/report_rars_midpoint_repeat.py --out uj_mid_repeat

No new parameters. Never read an official evaluation record.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from _rars_lab import RUNS
from _rars_reg_data import file_hash
from report_rars_cascade import _classroom
from report_rars_midpoint import KEY, KEYS, _aggregate, _categorical, _check, _improvement, _interactions, _pairs
from study_rars_reg_bank import ROOT


# ---- Compare the key residual against the full label, without changing query or padding
def _extra(raw: pd.DataFrame, previous: pd.DataFrame) -> pd.DataFrame:
    common = _pairs(raw, previous, False)
    rows = []
    for arm, label in (("bias", "vs_uniform"), ("natural", "vs_deployed"), ("vs_shuffled", "error_vs_shuffled")):
        current = common[common.arm.eq("error")].set_index(keys=KEY[:-1]+["contrast"], verify_integrity=True)
        current = current.sort_index().copy()
        ref = common[common.arm.eq(arm)].set_index(keys=KEY[:-1]+["contrast"], verify_integrity=True).sort_index()
        if arm == "natural":
            # The natural/reference comparison is only defined for the fused readout.
            current = current[current.index.get_level_values("contrast") == "fixed60"]
        if not current.index.equals(ref.index) or not current.repeat.equals(ref.repeat):
            raise ValueError("Misaligned draw")
        if arm == "bias" and not current.reference.equals(ref.reference):
            raise ValueError("Unmatched width")
        current["arm"] = label
        current["reference"] = ref.reference if arm == "vs_shuffled" else ref.candidate
        rows.append(current.reset_index())
    paired = pd.concat([common, *rows], ignore_index=True)
    if (paired.duplicated([*KEYS, "trial"]).any() or not paired.groupby(KEYS).size().eq(6).all()
            or len(paired[["suite", "dataset"]].drop_duplicates()) != 238):
        raise ValueError("Missing intervention, draw or dataset")
    return paired


def _decision(summary: pd.DataFrame, seeds: pd.DataFrame) -> dict:
    def main(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[(frame.contrast == "fixed60") & (frame.period == "repeat")
                     & frame.band.isin(["tabarena", "talent"]) & frame.arm.isin(["error", "vs_uniform"])]

    rows, trials = main(summary), main(seeds)
    result = {}
    for label in ("error", "vs_uniform"):
        sub = rows[rows.arm == label]
        group = trials[trials.arm == label]
        if len(sub) != 4 or len(group) != 12 or set(group.repeat) != {4, 5, 6}:
            raise ValueError("Wrong repeat table")
        result["improved_"+label] = int((sub.gain > 0.).sum())
        for name, n in (("auc", 30), ("talent", 200)):
            mask = (sub.metric == "auc") if n == 30 else (sub.band == "talent")
            row, = sub[mask].to_dict("records")
            selected = group[(group.band == row["band"]) & (group.metric == row["metric"])]
            if row["tables"] != n or len(selected) != 3 or not selected.tables.eq(n).all():
                raise ValueError("Unexpected primary metric")
            result[label+"_"+name] = dict(gain=row["gain"], positive=int((selected.gain > 0.).sum()),
                                           wins=row["wins"], losses=row["losses"])
    target = [result["error_auc"], result["error_talent"]]
    result["eligible"] = (result["improved_error"] >= 3 and result["improved_vs_uniform"] >= 3
                          and result["vs_uniform_auc"]["gain"] >= 0.
                          and all(x["gain"] > 0. and x["positive"] >= 2 and x["wins"] > x["losses"] for x in target))
    return result


# ---- Validate per-draw cost and matching endpoints before any decision
def main() -> None:
    """Retain the comparison to the natural width and all controls, including unpromising directions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Output must be a new experiment")
    raw, previous = (pd.DataFrame(_categorical(panel, 6)) for panel in ("qmid", "qmirror"))
    pairs = _extra(raw, previous)
    costs = []
    for suffix in ("1", "2", "3", "b1", "b2", "b3"):
        folder = RUNS / ("qmid"+suffix)
        for row in _classroom(folder.name).values():
            data = torch.load(folder / f"{row['id']}.pt", map_location="cpu", weights_only=True)
            costs.append(_check(row, data, 1+(row["c"] > 10), row["c"]))
    cost = pd.DataFrame(costs)
    if len(cost) != 1428 or cost.duplicated(["suite", "dataset", "trial"]).any():
        raise ValueError("Expected 6 training splits per dataset")
    summaries, tables, seeds = [], [], []
    for name, a, b in (("first", 1, 3), ("repeat", 4, 6), ("all", 1, 6)):
        sub = pairs[pairs.repeat.between(a, b)].copy()
        if not sub.groupby(KEYS).size().eq(b-a+1).all():
            raise ValueError(name)
        group = sub.drop(columns=["repeat", "trial"]).groupby(KEYS, as_index=False).mean(numeric_only=True)
        outcome = _interactions(_improvement(group))
        summaries.append(_aggregate(outcome).assign(period=name))
        tables.append(outcome.assign(period=name))
        if name != "all":
            seeds.append(_aggregate(_interactions(_improvement(sub)), False).assign(period=name))
    frames = dict(summary=pd.concat(summaries), tables=pd.concat(tables), stability=pd.concat(seeds), costs=cost)
    decision = _decision(frames["summary"], frames["stability"])
    dest = ROOT / args.out
    dest.mkdir(exist_ok=False)
    for key, frame in frames.items():
        frame.to_csv(dest / f"{key}.csv", index=False, float_format="%.17g", lineterminator="\n")
    decision.update(trials=len(costs), script=file_hash(Path(__file__)),
                    artifacts={p.name: file_hash(p) for p in dest.glob("*.csv")})
    (dest / "manifest.json").write_text(json.dumps(decision, sort_keys=True, indent=2)+"\n")
    print(decision)


if __name__ == "__main__":
    main()
