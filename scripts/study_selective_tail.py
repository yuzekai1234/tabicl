"""Class-level audit of scarce labels, including Rain's third target code.

    RUNNER=study_selective_tail GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a119_tail
    python scripts/study_selective_tail.py --name a119_tail --summary st119_tail

Use the original multiclass development split. Separately score Rain 0 vs 1
by conditional renormalization, and refit the entire pipeline using only
these two labels. The latter is a sensitivity analysis, not a correction to
the official suite. No class name appears in an estimator or a policy.
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

import eval_clf as bench
from study_selective_allocation import _choose
from study_selective_anchor import DeepLedger, RESULTS, View, _signature, _verify
from study_selective_floor import OUTPUTS, _methods


# ---- Predefined cohorts and matched metrics
LOGS = Path("/data/yzk/tabicl/logs/selective")
RAIN = "Rain_in_Australia"
TABLES = (RAIN, "rain01", "shuttle", "volkert")
SEEDS = (17, 71, 209, 312, 873)
POLICIES = ("guided", "floor2048", "sqrt", "equal")
BUDGETS = (4, 2)


def _scores(dataset: str, classes: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict:
    if not np.isfinite(pred).all() or not np.allclose(pred.sum(1), 1., atol=2e-5):
        raise ValueError("Nonfinite probabilities")
    metrics = bench.metrics(y, classes, pred, classes)
    for j, c in enumerate(classes):
        mask = y == c
        metrics[f"auc_{c}"] = roc_auc_score(mask, pred[:, j])
        metrics[f"loss_{c}"] = -np.log(pred[mask, j].clip(1e-15, 1.)).mean()
    if dataset in (RAIN, "rain01"):
        observed = np.isin(y, ["0", "1"])
        ix = np.searchsorted(classes, ["0", "1"])
        p = pred[observed][:, ix].astype(float)
        p = p / p.sum(1, keepdims=True).clip(1e-15)
        for key, score in bench.metrics(y[observed], classes[ix], p, classes[ix]).items():
            metrics["observed_" + key] = score
    return metrics


def _data(dataset: str) -> tuple:
    name = RAIN if dataset == "rain01" else dataset
    x, y = bench._load_talent(name, "train")
    query, truth = bench._load_talent(name, "val")
    if dataset == "rain01":
        keep = np.isin(y, ["0", "1"])
        x, y = x.iloc[keep], y[keep]
        # All validation features are passed to the model unchanged.
        # Only the downstream scoring function filters labels.
    return (name, 0, x, y, query), truth


@torch.no_grad()
def _evaluate(args: argparse.Namespace, dataset: str, trials: list[int]) -> list[dict]:
    batch, truth = _data(dataset)
    view = View.make(batch, args)
    ledger = DeepLedger(view.predictor)
    dense, costs = ledger.measure(lambda: view.deep(view.support))
    n, q = len(view.y), len(truth)
    _verify(costs | {"strategy": "dense"}, n, q, n)
    valid = np.isin(truth, ["0", "1"]) if dataset == "rain01" else np.ones(q, dtype=bool)
    classes = view.clf.classes_
    base = _scores(dataset, classes, truth[valid], view.proba(dense)[valid])
    result = []
    for trial, div, policy in itertools.product(trials, BUDGETS, POLICIES):
        seed = bench._seed(batch[0], batch[1], trial)
        k = math.ceil(n / div)
        ids = _choose(view, k, seed, policy, args)
        active = torch.bincount(view.y[ids].long(), minlength=len(classes)).cpu().numpy()[view.order]
        counts = {"count_" + c: v for c, v in zip(classes, active)}
        for tag, logits, cost, meta in _methods(view, ids, ledger, None, args, seed):
            summary = _verify(cost | meta | {"strategy": tag}, n, q, k)
            scores = _scores(dataset, classes, truth[valid], view.proba(logits)[valid])
            delta = {"d_" + key: (v - base[key]) * (100 if "auc" in key or "acc" in key else 1.)
                     for key, v in scores.items()}
            result.append(dict(
                dataset=dataset, trial=trial, div=div, policy=policy, output=tag.removeprefix("gated_"),
                n=n, q=q, scored=int(valid.sum()), k=k, indices=_signature(ids), **summary,
                **counts, **scores, **delta,
            ))
        print(dataset, trial, div, policy, flush=True)
    return result


# ---- Summaries of paired differences
def _summarize(args: argparse.Namespace) -> None:
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete audit")
    src, dst = RESULTS / args.name, RESULTS / args.summary
    data = pd.concat([pd.read_csv(p) for p in sorted(src.glob("tail_*.csv"))])
    keys = ["dataset", "trial", "div", "policy", "output"]
    expected = pd.MultiIndex.from_product([TABLES, SEEDS, BUDGETS, POLICIES, OUTPUTS], names=keys)
    if (not expected.sort_values().equals(data.set_index(keys).index.sort_values())
            or (data.groupby(keys[:-1])["indices"].nunique() != 1).any()):
        raise ValueError("Different active IDs or missing results")
    avg = data.drop(columns=["trial"]).groupby(["dataset", "div", "policy", "output"], as_index=False)
    dst.mkdir(exist_ok=False)
    avg.mean(numeric_only=True).to_csv(dst / "tables.csv", index=False, mode="x")
    data.to_csv(dst / "pairs.csv", index=False, mode="x")
    print("Audited", len(data), "class score vectors")


def main() -> None:
    """Use training and validation only, as in the main development suite."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if (not all(re.fullmatch("[a-z0-9_]+", s) for s in (args.name, args.summary or args.name))
            or not 0 <= args.shard < args.shards <= 20):
        p.error("Invalid folder or shard")
    if args.summary:
        _summarize(args)
        return
    args.encoder, args.seed, args.base = "first", 42, "guided"
    args.limit, args.penalty, args.adapt, args.modes = 4096, 24., 16, ["gated"]
    jobs = list(itertools.product(SEEDS, TABLES))[args.shard::args.shards]
    dst = RESULTS / args.name
    dst.mkdir(exist_ok=True)
    rows = []
    for name in TABLES:
        trials = [seed for seed, task in jobs if task == name]
        if trials:
            rows.extend(_evaluate(args, name, trials))
    pd.DataFrame(rows).to_csv(dst / f"tail_{args.shard:02d}.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
