"""Apply predeclared acceptance criteria to training-only regression panels.

    python scripts/report_rars_readout_expansion.py --out uj_expansion

Only compare decisions on the shared two training panels. No official
benchmark predictions or labels are required for the selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_reg_data import file_hash
from report_rars_signal_trials import KEYS, _aggregate, _continuous, _improvement
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Tie and rejection rules fixed in docs/rars_expansion_protocol.md
def choose(summary: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Reject a candidate unless it qualifies with both view protocols."""
    frame = summary[summary.contrast.eq("vs_locked") & summary.band.eq("all")].copy()
    if (set(frame.protocol) != {"paper", "single"} or len(frame) != 22 or not frame.tables.eq(66).all()
            or frame.duplicated(["arm", "protocol"]).any() or not frame.groupby("arm").size().eq(2).all()
            or not np.isfinite(frame[["gain", "symmetric", "delta_r2", "remove_best"]]).all(axis=None)):
        raise ValueError("Unbalanced selection panel")
    frame["passes"] = ((frame.wins > frame.losses) & (frame.remove_best > 0.) & (frame.symmetric > 0.)
                       & (frame.delta_r2 >= 0.))
    extra = summary[summary.contrast.eq("write_w0") & summary.band.eq("all")]
    check = extra[["protocol", "arm", "symmetric"]].rename(columns={"symmetric": "write0"})
    frame = frame.merge(check, on=["protocol", "arm"], how="left", validate="1:1")
    if frame.write0.isna().any():
        raise ValueError("Missing fixed donor")
    frame["passes"] &= frame.write0.gt(0.)
    by = frame.groupby("arm").agg(both=("passes", "all"), minimum=("symmetric", "min"))
    names = by.index[by.both].tolist()
    arm = "locked"
    if names:
        arm = "protect" if "protect" in names else min(names, key=lambda name: (-by.loc[name, "minimum"], name))
    frame["selected"] = frame.arm.eq(arm)
    return frame.join(by, on="arm").sort_values(["arm", "protocol"]), arm


def _check() -> pd.DataFrame:
    records = []
    for task, trial in schedule(["internal"]):
        match = None
        for name, protocol in (("rexp1", "paper"), ("rexp2", "single")):
            path = result_path(ROOT / name, task, trial)
            rec = torch.load(path, weights_only=True, map_location="cpu")
            info = rec["diagnostics"]
            signature = tuple(info[x] for x in ("risk", "before", "after", "increases", "move", "protect"))
            if (rec["protocol"] != protocol or rec["mode"] != "expansion" or rec["trial"] != trial
                    or rec["dataset"] != task.name or rec["k"] != (rec["n"]+3)//4
                    or (match is not None and signature != match)):
                raise ValueError("Source expansion or protocol changed")
            match = signature
            records.append(dict(suite=task.suite, dataset=task.name, trial=trial, protocol=protocol,
                                n=rec["n"], k=rec["k"], sha=file_hash(path), **info))
    receipts = pd.DataFrame(records)
    if len(receipts) != 396 or receipts.duplicated(["suite", "dataset", "trial", "protocol"]).any():
        raise ValueError("Expected 396 paired draws")
    return receipts


def main() -> None:
    """Archive the exact training-only rule, the contenders and the sensitivity to outliers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Choose a simple output name")
    traces = _check()
    draws = pd.DataFrame(_continuous("rexp1")+_continuous("rexp2"))
    if draws.duplicated(KEYS+["trial"]).any() or not draws.groupby(KEYS).size().eq(3).all():
        raise ValueError("Expected all three trials in both protocols")
    tables = _improvement(draws.drop(columns=["trial", "repeat"]).groupby(KEYS, as_index=False).mean(numeric_only=True))
    summary, seeds = _aggregate(tables), _aggregate(_improvement(draws), False)
    rule, arm = choose(summary)
    folder = ROOT / args.out
    folder.mkdir(exist_ok=False)
    for name, frame in dict(receipts=traces, summary=summary, decision=rule, tables=tables, stability=seeds).items():
        frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.17g", lineterminator="\n")
    record = dict(selected=arm, applied_to="development_only", reporter=file_hash(Path(__file__)),
                  pairs=len(traces), files={f.name: file_hash(f) for f in folder.glob("*.csv")})
    (folder / "decision.json").write_text(json.dumps(record, sort_keys=True, indent=2)+"\n")
    print("qualified", sorted(set(rule.loc[rule.both, "arm"])))
    print("selected", arm, file_hash(folder / "decision.json"))


if __name__ == "__main__":
    main()
