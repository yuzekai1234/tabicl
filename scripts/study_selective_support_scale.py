"""Stress the deployed single-context estimator at reduced support lengths.

    RUNNER=study_selective_support_scale GPUS=1,2 bash scripts/study_selective.sh a157_lengths
    python scripts/study_selective_support_scale.py --name a157_lengths --summary st157_lengths

For the omitted-bank projection grid add --projections to both commands.
The probe and active identities must agree between matched settings.
Alternatively set --single_bank on both commands for thirteen new support
draws, all production queries, and an eighth, a quarter or half of each draw.

Use --fold_bank on both commands for the paired cross-fitting comparison.
All inputs are from the original eight development tasks. Draw a new
stratified support sample on each trial, leaving validation queries intact.
The optional Rain 0/1 sensitivity fit filters training labels first, with
no filtering of queries until scoring. Each treatment constructs a new
estimator and executes one joint call. These are accuracy diagnostics.
"""

from __future__ import annotations

import argparse
import itertools
import math
import re

import numpy as np
import pandas as pd
import torch

from _selective_splits import LONGDEV
import benchmark_selective_scale as scale
import eval_clf as bench
import study_selective_anchor as anchor
from study_selective_tail import RAIN, LOGS, _data, _scores


# ---- Same preprocessing and real query identities at each scale
SEEDS = (17, 71, 209)
BUDGETS = (4, 2)
METHODS = ("sample", "p512", "p1024", "p2048", "p4096", "nofloor", "fraction", "notree", "raw", "output")
PROJECTIONS = (
    "sample", "project", "projectbase", "projectfloor", "projectlocal", "projectonly",
    "posterior", "prior", "posteriorfloor", "dualmemory", "fast",
)
SINGLE_BANK = ("sample", "cut", "count", "loobase", "loo", "looshift", "looboth", "loolocal")
FOLD_BANK = ("looboth", "foldbase", "foldplain", "foldshift", "fold")
DRAW_SEEDS = (*SEEDS, 312, 873, 901, 902, 903, 904, 905, 906, 907, 908)
KEYS = ["dataset", "cap", "trial"]
DENSE = "t1_codes_first/1/0"


def _jobs(single: bool = False) -> list[tuple]:
    cohorts = [*itertools.product((*LONGDEV, "rain01"), (8192, 16384)), (RAIN, 0), ("rain01", 0)]
    return [(dataset, cap, trial) for trial in (DRAW_SEEDS if single else SEEDS) for dataset, cap in cohorts]


def _point(method: str, divisor: int, n: int, seed: int):
    args = argparse.Namespace(target=8192, ckpt=scale.OFFICIAL, seed=42)
    if method == "full":
        point = DENSE
    elif method == "sample":
        budget = "bp1250" if divisor == 8 else f"f{100 // divisor}"
        point = f"t1_codessample_first/1/{budget}"
    elif method in SINGLE_BANK or method in FOLD_BANK:
        budget = "bp1250" if divisor == 8 else f"f{100 // divisor}"
        point = f"a1_sample_codes{method}_4096_first/1/{budget}"
    elif method in PROJECTIONS:
        point = f"a1_guided_codes{method}_4096_first/1/f{100 // divisor}"
    else:
        limit = int(method[1:]) if method.startswith("p") else 4096
        point = f"a1_guided_codesfast_{limit}_first/1/f{100 // divisor}"
    algorithm, cfg = scale._resolve(args, point, n, "amp")
    estimator = scale._new(algorithm, cfg, seed)
    if method in ("raw", "notree"):
        estimator.set_params(leaf_memory="none", leaf_graph=False, leaf_replay=False)
    if method == "raw":
        estimator.set_params(readout="hold", inverted_min_keys=0)
    if method == "output":
        estimator.set_params(feature_groups="none")
    if method in ("nofloor", "fraction"):
        minimum = min(2048, math.ceil(n / 32)) if method == "fraction" else 0
        estimator.set_params(min_class_rows=minimum)
    return estimator


@torch.no_grad()
def _run(dataset: str, cap: int, trial: int, methods: tuple) -> list[dict]:
    (name, split, x, y, query), labels = _data(dataset)
    seed = bench._seed(name, split, trial)
    rows = bench._subsample(np.arange(len(y)), y, cap or None, bench._seed(name, split, trial + 300))
    x, y = x.iloc[rows], y[rows]
    n = len(rows)
    if cap and n != cap:
        raise ValueError("Missing training rows")
    valid = np.isin(labels, ["0", "1"]) if dataset == "rain01" else np.ones(len(query), dtype=bool)
    records = []
    divisors = (8, *BUDGETS) if methods in (SINGLE_BANK, FOLD_BANK) else BUDGETS
    for divisor, method in [(1, "full"), *itertools.product(divisors, methods)]:
        estimator = _point(method, divisor, n, seed).fit(x, y)
        ledger = anchor.DeepLedger(estimator.engine_.model_.icl_predictor)
        scores, cost = ledger.measure(lambda: estimator.predict_proba(query))
        k = math.ceil(n / divisor)
        if estimator.support_slots_ != k or estimator.n_contexts_ != 1:
            raise ValueError("Unexpected support rows")
        charge = anchor._verify(dict(cost, probes=len(estimator.probes_), strategy=method), n, len(query), k)
        if dataset in (RAIN, "rain01"):
            metrics = _scores(dataset, estimator.classes_, labels[valid], scores[valid])
        else:
            metrics = bench.metrics(labels, estimator.classes_, scores, estimator.classes_)
        metrics.update(scale._reliability(y, labels[valid], estimator.classes_, scores[valid]))
        records.append(dict(
            dataset=dataset, cap=cap, trial=trial, n=n, q=len(query), divisor=divisor, method=method,
            active=k, probes=len(estimator.probes_), selection=estimator.selected_by_,
            ids=anchor._signature(estimator.ids_), reserved=anchor._signature(estimator.reserved_),
            **charge, **metrics,
        ))
    return records


# ---- Validate every job and the controlled comparisons
def _arms(args: argparse.Namespace) -> tuple:
    if args.fold_bank:
        return FOLD_BANK
    if args.single_bank:
        return SINGLE_BANK
    return PROJECTIONS if args.projections else METHODS


def _summary(args: argparse.Namespace) -> None:
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete run")
    frames = [pd.read_csv(f) for f in (scale.RESULTS / args.name).glob("scale_*.csv")]
    runs = pd.concat(frames, ignore_index=True)
    index = KEYS + ["divisor", "method"]
    methods = _arms(args)
    divisors = (8, *BUDGETS) if args.single_bank or args.fold_bank else BUDGETS
    specs = [(1, "full"), *itertools.product(divisors, methods)]
    jobs = [(*j, d, m) for j in _jobs(args.single_bank or args.fold_bank) for d, m in specs]
    grid = pd.MultiIndex.from_tuples(jobs, names=index)
    if not grid.sort_values().equals(runs.set_index(index).index.sort_values()):
        raise ValueError("Incomplete method or seed grid")
    pairs = runs[runs.method != "full"].copy()
    arms = [("p4096", "raw", "output", "notree")]
    if args.projections:
        arms = [
            ("project", "projectbase", "projectlocal", "projectonly", "posterior", "prior"),
            ("projectfloor", "posteriorfloor", "fast", "dualmemory"),
        ]
        if pairs.loc[pairs.method.str.startswith("project"), "calibration_updates"].sum():
            raise ValueError("Probe-free predictors executed extra rows")
    if args.single_bank or args.fold_bank:
        arms = [FOLD_BANK if args.fold_bank else SINGLE_BANK[1:]]
        if pairs.calibration_updates.sum() or pairs.summaries.sum() or not (pairs.layers == 12).all():
            raise ValueError("Expected exactly twelve probe-free single-context layers")
    for strategies in arms:
        same = pairs[pairs.method.isin(strategies)]
        groups = same.groupby([*KEYS, "divisor"])
        if (groups[["ids", "reserved"]].nunique() != 1).any().any():
            raise ValueError("Different rows for the input/output controls")
    reference = runs[runs.method == "full"].set_index(KEYS)
    base = reference.reindex(pairs.set_index(KEYS).index)
    for key in ("auc", "logloss", "brier", "ece", "tail_logloss", "observed_auc", "observed_logloss",
                "auc_0", "auc_1", "auc_2"):
        pairs["d_" + key] = (pairs[key].to_numpy() - base[key].to_numpy()) * (100 if "auc" in key else 1)
    if not np.isfinite(pairs[["d_auc", "d_logloss"]]).all().all():
        raise ValueError("Missing metric")
    group = ["cap", "divisor", "method"]
    tables = pairs.groupby(group + ["dataset"], as_index=False).mean(numeric_only=True)
    valid = tables[(tables.dataset != "rain01") & (tables.cap > 0)]
    summary = valid.groupby(group, as_index=False).mean(numeric_only=True)
    worst = valid.groupby(group).d_auc.min().rename("worst").reset_index()
    summary = summary.merge(worst, on=group, validate="one_to_one")
    dst = scale.RESULTS / args.summary
    dst.mkdir(exist_ok=False)
    for name, frame in (("runs", runs), ("tables", tables), ("summary", summary), ("pairs", pairs)):
        frame.to_csv(dst / f"{name}.csv", index=False, mode="x")
    print("Verified", len(jobs), "single-context predictions")


def main() -> None:
    """Use real support draws and fixed validation queries at two length cutoffs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--summary")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--single_bank", action="store_true", help="Resample supports for one-bank posterior writes")
    options.add_argument("--projections", action="store_true", help="Compare row posterior updates on the same splits")
    options.add_argument("--fold_bank", action="store_true", help="Pair holdout and fold calibration on the same K")
    args = parser.parse_args()
    if (not all(re.fullmatch("[a-z0-9_]+", s) for s in (args.name, args.summary or args.name))
            or not 0 <= args.shard < args.shards <= len(_jobs(args.single_bank or args.fold_bank))):
        parser.error("Invalid output folder or shard")
    if args.summary:
        _summary(args)
        return
    root = scale.RESULTS / args.name
    root.mkdir(exist_ok=True)
    dest = root / f"scale_{args.shard:02d}.csv"
    with scale._resident(True, scale.OFFICIAL):
        frames = []
        methods = _arms(args)
        for job in _jobs(args.single_bank or args.fold_bank)[args.shard::args.shards]:
            frames.extend(_run(*job, methods))
            print(job, len(frames), flush=True)
    pd.DataFrame(frames).to_csv(dest, mode="x", index=False)


if __name__ == "__main__":
    main()
