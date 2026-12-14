"""Assemble the complete pre-lock and first post-lock development ledgers on A800.

    python scripts/report_rars_unified_catalog.py --out uj_dev
    python scripts/report_rars_unified_catalog.py --followup --out uj_dev_extra

Use after report_rars_lab and report_rars_reg_rei. Tables in an arm always
have weight one. This script assembles receipts, never selects an arm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from _rars_value_ledger import digest
from study_rars_reg_bank import ROOT


# ---- Three exact training splits per trial bundle. Repeat bundles use alternate seeds.
SERIES = (
    "resid residf resrep resrepf separatev "
    "separateb rellink rellinkf carry carryf "
    "carryrep carryrepf lev levf levrep "
    "levrepf uinj uinjf scop scopf "
    "urep urepf shrink shrinkf scoprep "
    "scoprepf shrinkrep shrinkrepf treeprior treepriorb "
    "infor inforf fblend fblendb fanchor "
    "fanchorb folded foldedb scopula scopulab "
    "deflate deflateb swaplaw swaplawb postvar "
    "postvarb uroute urouteb fresp frespb "
).split()
REAL = (
    "rs01 rs02 rs03 rs04 rs05 rs06 rs07 rs08 rs09 rs10 rs11 rs12 "
    "rm01 rm02 rm03 rf01 rf02 rf03 rf04 rjacff01"
).split()
FOLLOWUP = (
    "fca fpq fcab fpqb gform mpair qsim qboost "
    "qread qrot qscale qpress qbil qsec qsrc qlaw "
    "qpressb qrad qpart qvar qvarb qlift qmirror qgrid "
    "qalign qmirrorb qmid qcondition qmidb qfoldmatch qcov"
).split()
REAL_FOLLOWUP = (
    "rca01 rparity01 rgram01 rloc1 rloc2 rsim01 rboost01 rread01 "
    "rphase01 rscale02 rpress01 rpool1 rpool2 rbil01 rsec01 rsrc01 "
    "rpress02 rshr1 rshr2 rpart1 rvar1 rlift1 rmirror1 ralign1 "
    "rdisp1 rdisp2 rexp1 rexp2 rmid1 rcondition1 rfoldmatch1 rcov1"
).split()
WRITE = ROOT.parent / "write"


def classification_run(prefix: str, suffix: str) -> str:
    """Use the clean full retry for draw three. The failed original remains in its own directory."""
    name = prefix+suffix
    return "qconditionr3" if name == "qcondition3" and (WRITE / "qconditionr3").is_dir() else name


def _classification(followup: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, files = [], []
    panels, offset = (FOLLOWUP, 184) if followup else (SERIES, 134)
    for code, prefix in enumerate(panels, offset):
        units = []
        for number in (1, 2, 3):
            run = classification_run(prefix, str(number))
            folder = WRITE / run
            frame = pd.read_csv(folder / "summary.csv", float_precision="round_trip")
            receipts = sorted(folder.glob("part_*.jsonl"))
            done = [json.loads(line) for path in receipts for line in path.read_text().splitlines()]
            if (len(done) != 238 or any("error" in r for r in done)
                    or frame.arm.duplicated().any() or (frame.n != 238).any() or not len(frame)):
                raise ValueError(("Incomplete development panel", run, len(done)))
            command = (folder / "reproduce.sh").read_text().strip()
            files.append(dict(archive=f"dev{code}", run=run, arms=len(frame), summary=digest(folder / "summary.csv"),
                              command=command, hashes="|".join(digest(path) for path in receipts)))
            units.append(frame.assign(run=run, archive=f"dev{code}", panel=prefix))
        if not all(set(u.arm) == set(units[0].arm) for u in units):
            raise ValueError("Different arm membership")
        rows.extend(units)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(files)


def _regression(followup: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, files = [], []
    for name in (REAL_FOLLOWUP if followup else REAL):
        folder = ROOT / name / "report"
        summary = pd.read_csv(folder / "summary.csv", float_precision="round_trip")
        data = pd.read_csv(folder / "draws.csv", dtype={"dataset": str})
        if (data.duplicated(["suite", "dataset", "trial", "mode", "arm"]).any()
                or (data.groupby(["mode", "arm"]).size() != 198).any()
                or (summary[summary.suite == "all"].tables != 66).any()):
            raise ValueError(("Wrong regression comparison", name))
        # Read view count and mode from the original archive, never from the score.
        one = next((ROOT / name / "tune").glob("*.pt"))
        record = torch.load(one, map_location="cpu", weights_only=True)
        mode, protocol = record.get("mode", record.get("study", "fusion")), record["protocol"]
        files.append(dict(run=name, mode=mode, protocol=protocol, summary=digest(folder / "summary.csv"),
                          draws=digest(folder / "draws.csv"), tables=digest(folder / "tables.csv")))
        rows.append(summary.assign(run=name, study=mode, protocol=protocol))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(files)


def main() -> None:
    """Archive all candidates, including unsuccessful controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Local folder names only")
    frames = {}
    frames["classification"], frames["classification_runs"] = _classification(args.followup)
    frames["regression"], frames["regression_runs"] = _regression(args.followup)
    folder = ROOT / args.out
    folder.mkdir(exist_ok=False)
    for name, frame in frames.items():
        frame.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n", float_format="%.17g")
        print(name, len(frame))


if __name__ == "__main__":
    main()
