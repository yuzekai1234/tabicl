"""Confirm measurement completeness, shape accounting and per-table trade-offs.

    python scripts/report_selective_flops.py --name a325_check --summary flops_325_check
    python scripts/report_selective_flops.py --name a324_again --summary flops_324_again

No inference. AUC contrasts are percentage points. Averages are over
support draws, then splits, then equally weighted datasets within a suite.
Report both mean table FLOP ratios and summed FLOPs separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

import _selective_flop_audit as billing
import study_selective_flops as study


# ---- Verify one full-context prediction and one complete grid per split
ROOT = study.study.scale.RESULTS
LOGS = study.study.native.LOGS
UNIT = ["suite", "dataset", "split", "row_key"]
DRAW = UNIT + ["trial", "divisor"]
TABLE = ["suite", "dataset", "family", "strict_source", "band", "divisor", "arm"]
FAMILY = ["suite", "band", "divisor", "arm"]
MARGINS = ["stratified", "subset", "count", "late", "input", "enhanced", "base", "union"]
METRICS = ["auc", "logloss", "acc", "covered"]


def _arms(cfg: argparse.Namespace) -> set[str]:
    return {"stratified", "subset", "count"} | {k + "_" + s for k in cfg.kinds for s in (
        "late", "full", *cfg.rules, *(r + "_input" for r in cfg.rules)
    )}


def _validate(data: pd.DataFrame, cfg: argparse.Namespace) -> None:
    all_arms = _arms(cfg)
    units = data.groupby(UNIT)
    full = data[data.arm == "full"]
    base = data[data.arm != "full"]
    fixed = base[~base.arm.str.endswith("_full") & base.arm.ne("stratified")]
    same = fixed.groupby(DRAW)
    restored = base[base.arm.str.endswith("_full")]
    if (data.duplicated(DRAW + ["arm"]).any() or full.duplicated(UNIT).any()
            or len(full) != len(units) or (full.trial != 0).any() or (full.divisor != 1).any()
            or units[["n", "q", "columns", "c", "d"]].nunique().ne(1).any().any()
            or set(base.arm) != all_arms or set(base.trial) != set(cfg.seeds)
            or set(base.divisor) != set(cfg.profiles)
            or not base.groupby(DRAW).size().eq(len(all_arms)).all()
            or len(base) != len(units) * len(all_arms) * len(cfg.seeds) * len(cfg.profiles)
            or not same[["assigned", "neural", "slots"]].nunique().eq(1).all().all()
            or not pd.concat([full, restored]).groupby(UNIT).assigned.nunique().eq(1).all()
            or not base[~base.arm.str.endswith("_full")].groupby(DRAW).neural.nunique().eq(1).all()
            or not np.isfinite(data[METRICS]).all().all()):
        raise ValueError("Unpaired or incomplete fixed-budget comparison")
    # Identical score families must use the same table geometry and search.
    for name in cfg.kinds:
        group = base[base.arm.str.startswith(name + "_")].groupby(DRAW)
        same_work = ["aux_search_mm", "aux_ivf_rows", "aux_trees", "index_matmul", "metric_matmul",
                     "support_matmul", "query_matmul", "calibrate_matmul"]
        if not group[same_work].nunique().eq(1).all().all():
            raise ValueError("Matched reader arms have different address work")


def _read(name: str) -> tuple[pd.DataFrame, dict]:
    if (LOGS / name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete workers")
    paths = sorted((ROOT / name).glob("bill_*.jsonl"))
    results, files, expected = [], {}, None
    for i, path in enumerate(paths):
        meta = json.loads(path.with_suffix(".json").read_text())
        args = meta["args"]
        if args.pop("shard") != i or args["name"] != name:
            raise ValueError("Wrong manifest")
        common = dict(args=args, hashes=meta["hashes"], spec=meta["spec"], torch=meta["torch"])
        if expected is None:
            expected = common
            arch = billing.architecture(meta["spec"])
            cfg = argparse.Namespace(**args)
            jobs, _ = study._inventory(cfg)
            if len(jobs) != len(paths):
                raise ValueError("Incorrect job count")
        if expected != common:
            raise ValueError("Mismatched code, model or settings")
        job = jobs[i]
        key = job["suite"], job["dataset"]
        if meta["tables"] != [list(key)]:
            raise ValueError("Missing or unexpected source")
        splits = set()
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for line in f:
                digest.update(line)
                row = json.loads(line)
                if (row["suite"], row["dataset"]) != key:
                    raise ValueError("Inconsistent file")
                splits.add(row["split"])
                results.append(billing.audit(row, arch))
        if len(splits) != job["splits"]:
            raise ValueError("Incomplete folds")
        files[path.name] = digest.hexdigest()
    if not results:
        raise ValueError("No records")
    raw = pd.DataFrame(results)
    _validate(raw, cfg)
    return raw, dict(**expected, data=files)


# ---- All contrasts use measured comparisons, including the same shallow evidence on N
def _reference(arm: str, key: str) -> str:
    if key in ("stratified", "subset", "count"):
        return key
    if "_" not in arm:
        return ""
    group, variant = arm.split("_", 1)
    if key in ("base", "union"):
        return key + "_" + variant
    if key == "input":
        return arm + "_input" if variant in ("resolution", "variance") else ""
    if key == "enhanced":
        return group + "_full" if variant in ("resolution", "variance", "late") else ""
    if key == "late":
        return group + "_late" if variant in ("resolution", "variance") else ""
    raise KeyError(key)


def _pairs(data: pd.DataFrame) -> pd.DataFrame:
    dense = data[data.arm.eq("full")].set_index(UNIT)[METRICS].add_prefix("ref_")
    out = data[data.arm.ne("full")].join(dense, on=UNIT, validate="many_to_one").copy()
    out["band"] = np.where(out.n >= 16384, "long", "medium")
    for score in ("auc", "logloss", "acc"):
        out["d_" + score] = (out[score] - out["ref_" + score]) * (1 if score == "logloss" else 100.)
    out["low05"] = out.d_auc.lt(-.5).astype(float)
    for score in ("neural", "covered", "plus_solve", "plus_aux_scalar", "ivf_unpacked_low",
                  "ivf_unpacked_high", "tf_col", "tf_row", "tf_icl", "decoder"):
        out[score + "_ratio"] = out[score] / out.ref_covered
    matrix = out.set_index(DRAW + ["arm"], verify_integrity=True)
    out["partition"] = matrix.assigned.reindex(pd.MultiIndex.from_frame(out[DRAW].assign(arm="subset"))).to_numpy()
    for label in MARGINS:
        lookup = out.arm.map(lambda name: _reference(name, label))
        same = matrix.reindex(pd.MultiIndex.from_frame(out[DRAW].assign(arm=lookup)))
        out[label + "_auc"] = (out.auc - same.auc.to_numpy()) * 100.
        out[label + "_ll"] = out.logloss - same.logloss.to_numpy()
        out[label + "_delta"] = out.covered - same.covered.to_numpy()
    return out


def _tables(pairs: pd.DataFrame) -> pd.DataFrame:
    # Use means of per-split ratios. Never weight an easy, large table more for having more examples.
    split = pairs.groupby(TABLE + ["split"]).mean(numeric_only=True).drop(columns=["trial"])
    grouped = split.groupby(level=TABLE)
    rows = grouped.mean()
    fine = pairs.groupby(TABLE)
    rows["min_draw"] = fine.d_auc.min()
    rows["max_draw"] = fine.d_auc.max()
    rows["splits"] = grouped.size()
    rows["seeds"] = fine.trial.nunique()
    rows["max_n"] = fine.n.max()
    rows["min_n"] = fine.n.min()
    return rows.reset_index()


def _summary(rows: pd.DataFrame) -> pd.DataFrame:
    result = []
    rng = np.random.default_rng(20261213)
    for key, block in rows.groupby(FAMILY):
        x = block.d_auc
        n = len(x)
        standard = block.drop(columns=["strict_source"]).mean(numeric_only=True).to_dict()
        standard.update(zip(FAMILY, key))
        standard.update(units=n, wins=int(x.gt(0.).sum()), ll_wins=int(block.d_logloss.lt(0.).sum()),
                        joint=int((x.gt(0.) & block.d_logloss.lt(0.)).sum()),
                        lost_02=int(x.lt(-.2).sum()), lost_05=int(x.lt(-.5).sum()),
                        worst_name=block.loc[x.idxmin(), "dataset"], worst=x.min(), median=x.median(),
                        best_name=block.loc[x.idxmax(), "dataset"], best=x.max(),
                        drop_best=x.sort_values().iloc[:-1].mean(), median_ll=block.d_logloss.median(),
                        ratio_sum=block.covered.sum() / block.ref_covered.sum(),
                        ratio_min=block.covered_ratio.min(), ratio_max=block.covered_ratio.max())
        samples = rng.integers(0, n, size=(20000, n))
        for label in ("d_auc", "d_logloss", "covered_ratio", *[s + "_auc" for s in MARGINS]):
            vals = block[label]
            if vals.isna().all():
                continue
            if vals.isna().any():
                raise ValueError("Incomplete paired outcome")
            if n > 1:
                boot = vals.to_numpy()[samples].mean(1)
                standard[label + "_lo"], standard[label + "_hi"] = np.quantile(boot, [.025, .975])
            if label.endswith("_auc"):
                standard[label + "_wins"] = int(vals.gt(0.).sum())
        result.append(standard)
    return pd.DataFrame(result)


def main() -> None:
    """Validate the complete raw ledger before creating a fresh results directory."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary", required=True)
    args = p.parse_args()
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in (args.name, args.summary)):
        p.error("Invalid study identifiers")
    data, proof = _read(args.name)
    pairs = _pairs(data)
    rows = _tables(pairs)
    result = _summary(rows)
    target = ROOT / args.summary
    target.mkdir(exist_ok=False)
    for label, df in (("summary", result), ("tables", rows), ("draws", pairs), ("full", data[data.arm.eq("full")])):
        df.to_csv(target / f"{label}.csv", index=False, mode="x")
    with (target / "proof.json").open("x") as output:
        json.dump(proof, output, indent=2)
    print("Verified", len(data), "predictions,", len(rows), "table contrasts,", len(result), "suite averages")


if __name__ == "__main__":
    main()
