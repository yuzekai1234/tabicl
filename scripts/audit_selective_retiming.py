"""Describe matched wall-time stability across an engineering rerun.

    python scripts/audit_selective_retiming.py --original a226_wall --repeat a230_wall --out repeat_254

Do not repair the first grid or substitute any of its scores. Validate each
successful observation against the second grid. Only tables with complete
baseline+candidate pairs in both can contribute to speed stability.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

import summarize_selective_scale as scale
from study_selective_boundary import FULL, QUARTER


# ---- Locked rerun policy for the original CUDA launch error
NEW_FILES = {"study_selective_bound.py", "_sdpa_batch.py"}
ERROR = "CUDA error: invalid configuration argument"
ID = scale.KEYS + ["point"]
GROUPS = ("long_tabarena", "long_talent", "medium_tabarena", "medium_talent")


def _manifests(prior: dict, current: dict) -> None:
    if {k: v for k, v in prior["args"].items() if k not in ("name", "shard")} != {
        k: v for k, v in current["args"].items() if k not in ("name", "shard")
    }:
        raise ValueError("Changed timing arguments")
    old, new = prior["hashes"], current["hashes"]
    extra = set(new) - set(old)
    if (len(extra) != 2 or {Path(p).name for p in extra} != NEW_FILES
            or not all(new.get(p) == digest for p, digest in old.items())):
        raise ValueError("Source changes outside the SDPA wrapper")


def _failed(rows: pd.DataFrame, number: int) -> None:
    if (len(rows) != number or rows.duplicated(ID).any() or not rows.dataset.eq("accelerometer").all()
            or not rows.suite.eq("talent").all() or not rows.rep.eq(-1).all()
            or not rows.error.astype(str).str.contains(ERROR, regex=False, na=False).all()):
        raise ValueError("Unregistered failure: report separately")


def _first(run: str, repeat_meta: dict, problem: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = scale.RESULTS / run
    expected = int(problem)
    if int((scale.LOGS / run / "exit_code").read_text()) != expected:
        raise ValueError(f"Unexpected launch status for {run}")
    parts, hashes = [], None
    for i, p in enumerate(sorted(root.glob("scale_*.csv"))):
        meta = json.loads(p.with_suffix(".json").read_text())
        _manifests(meta, repeat_meta)
        args = meta["args"]
        data = pd.read_csv(p, dtype={"split": str})
        if (args["name"] != run or args["shard"] != i or set(meta["jobs"]) != set(data.dataset)
                or hashes is not None and hashes != meta["hashes"]):
            raise ValueError("Different header or shard placement")
        hashes = meta["hashes"]
        parts.append(data)
    if len(parts) != repeat_meta["args"]["shards"]:
        raise ValueError("Missing original shards")
    raw = pd.concat(parts, ignore_index=True)
    error = raw.error.fillna("").ne("")
    failures = raw[error]
    _failed(failures, 17 * expected)
    good = raw[~error]
    exceptional = good.dataset.eq("accelerometer") & good.suite.eq("talent")
    normal = scale._validate(good[~exceptional].copy(), args)
    tables = [normal]
    if problem:
        remaining = [t for t in args["points"] if t not in set(failures.point)]
        tables.append(scale._validate(good[exceptional].copy(), dict(args, points=remaining)))
    return pd.concat(tables, ignore_index=True), failures


def _pair(old: pd.DataFrame, new: pd.DataFrame, errors: pd.DataFrame) -> pd.DataFrame:
    """Require paired support draw and exactly all predicted missing operating points."""
    all_keys = pd.concat([old[ID], errors[ID]], ignore_index=True)
    full = all_keys.merge(new[ID], on=ID, how="outer", validate="one_to_one", indicator=True)
    if not full._merge.eq("both").all():
        raise ValueError("Unexpected rerun grid")
    keys = scale.KEYS + scale.SHAPE + scale.CONFIG + ["selection_sha"]
    pair = old.merge(new, on=keys, how="inner", validate="one_to_one", suffixes=("_old", ""))
    if len(pair) != len(old):
        raise ValueError("Original rows or selection identifiers changed")
    for metric in (*scale.QUALITY, "tail_logloss"):
        if not np.array_equal(pair[metric].isna(), pair[metric + "_old"].isna()):
            raise ValueError("Missing validation metrics")
        pair["gap_" + metric] = (pair[metric] - pair[metric + "_old"]).abs()
    pair["log_drift"] = np.log(pair.cold_ms / pair.cold_ms_old)
    return pair


def _speed(groups: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric = ["cold_ms", "cold_ms_old"]
    base = groups[groups.point == FULL].set_index(scale.KEYS)[metric]
    arm = groups[groups.point == QUARTER]
    paired = arm.join(base.add_prefix("full_"), on=scale.KEYS, how="inner", validate="one_to_one")
    if paired.empty:
        raise ValueError("No complete baseline and quarter measurements")
    for suffix in ("", "_old"):
        paired["ratio" + suffix] = np.log(paired["full_cold_ms" + suffix] / paired["cold_ms" + suffix])
    paired["band"] = np.where(paired.n >= 16384, "long", "medium")
    table = paired.groupby([*scale.TABLE, "band"], as_index=False).mean(numeric_only=True)
    rows = []
    for (scope, band), part in table.groupby(["suite", "band"]):
        change = part.ratio - part.ratio_old
        rows.append(dict(
            scope=scope, band=band, units=len(part), speed_old=np.exp(part.ratio_old.mean()),
            speed=np.exp(part.ratio.mean()), relative=np.exp(change.mean()),
            sign_flips=int(((part.ratio > 0.) != (part.ratio_old > 0.)).sum()),
            median_factor=np.exp(change.abs().median()), max_factor=np.exp(change.abs().max()),
        ))
    return table, pd.DataFrame(rows)


def main() -> None:
    """Export paired drift and every failed point alongside the complete new grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "repeat", "out"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", value) for value in vars(args).values()):
        parser.error("Invalid run")
    pairs, errors = [], []
    for stage in GROUPS:
        second, cfg = scale._read(args.repeat + "_" + stage)
        first, missing = _first(args.original + "_" + stage, cfg, stage == "long_talent")
        pairs.append(_pair(first, second, missing))
        errors.append(missing)
    data = pd.concat(pairs, ignore_index=True)
    failed = pd.concat(errors, ignore_index=True)
    if len(data) + len(failed) != 71 * 42:
        raise ValueError("Missing split or grid point")
    tables, summary = _speed(data)
    dst = scale.RESULTS / args.out
    dst.mkdir(exist_ok=False)
    for name, frame in (("pairs", data), ("failures", failed), ("summary", summary), ("tables", tables)):
        frame.to_csv(dst / f"{name}.csv", index=False, mode="x")
    print(len(data), "pairs. Gaps", data.filter(regex="^gap_").max().to_dict())
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
