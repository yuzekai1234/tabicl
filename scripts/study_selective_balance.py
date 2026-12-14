"""Can feature balancing inside every class reduce sampling error?

    RUNNER=study_selective_balance GPUS=4,5,6,7 bash scripts/study_selective.sh a195_balance \
        --profiles 1/4 1/8 1/2 --sample_seeds 17 71 209 --encoder first --balance_jobs
    python scripts/study_selective_balance.py --name a195_balance --summary st195_balance

Every injected representation, support count and output score comes from
the same single-view production estimator. The allocation observes no
queries or query labels. Selection changes only the IDs within classes, never any of the quotas.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
from _selective_balance import RULES, choose
from study_selective_label_source import _verify
from study_selective_loo import _view
from tabicl._model._anchor_policy import AnchorPlan
from tabicl.selective import AnchorClassifier


# ---- Production one-bank posterior at a fixed row count
MODES = ("raw", "shift", "dual", "shallow")


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k = len(y), clf.n_classes_, len(ids)
    if len(probes) or args.encoder != "first":
        raise ValueError("Expected a single joint context with the deployed precision")
    plan = AnchorPlan(ids, probes, None, "fixed", None)
    estimator = AnchorClassifier(
        model_path=anchor.OFFICIAL, active_rows=k, probe_rows=args.limit, feature_groups="repeats",
        readout="direct", row_memory="wide", cross_read="loo", prior_shift="both",
        preprocessing="codes", encoder="first", sample_seed=seed, device="cuda:0", use_amp=True, blend=.25,
    )._fit_view(clf, args.encoder, x[:n], y, plan)
    (result, prior), cost = ledger.measure(lambda: estimator._forward(x[n:]))
    yield "raw", result, cost
    yield "shift", result + estimator.shift_, cost
    yield "dual", estimator._correct(x[n:], result, prior), cost
    yield "shallow", prior + estimator.shallow_shift_, fair._cost(depth=len(dense_cost["calls"]))
    labels = y.long()
    baseline = AnchorPlan.build(x[:n], y, c, k, seed, args.limit, "sample", 2048)
    target = torch.bincount(labels[baseline.ids], minlength=c)
    if not torch.equal(torch.bincount(labels[ids], minlength=c), target):
        raise ValueError("A selector changed the baseline quota")
    bank = x[:n].float()
    bank = ((bank - bank.mean(0)) / bank.std(0, correction=0).clamp_min(1e-6)).clamp(-4., 4.)
    hot = torch.nn.functional.one_hot(labels, c).float()
    mean = (hot.T @ bank) / hot.sum(0).clamp_min(1.)[:, None]

    def discrepancy(rows: Tensor) -> float:
        value = hot[rows].T @ bank[rows]
        residual = value - mean * target[:, None]
        return float(residual.square().sum() / k)

    record = dict(
        gap=discrepancy(ids), reference_gap=discrepancy(baseline.ids),
        changed=int(len(torch.cat((ids, baseline.ids)).unique()) - k), seed=seed, n=n, k=k, indices=anchor._signature(ids),
        total=torch.bincount(labels, minlength=c).tolist(),
        active=torch.bincount(labels[ids], minlength=c).tolist(),
    )
    with (anchor.RESULTS / args.name / f"balance_{args.shard:02d}.jsonl").open("a") as fp:
        print(json.dumps(record), file=fp)


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, choose, _view)


def main() -> None:
    """Compare a class-stratified sample with ordered picks and moment balancing."""
    parser = anchor.parser(RULES)
    parser.set_defaults(selectors=list(RULES), encoder="first")
    parser.add_argument("--limit", type=int, default=4096)
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary, _verify)
        return
    files = (Path(__file__), Path(fair.__file__), Path(__file__).with_name("_selective_balance.py"),
             Path(__file__).with_name("study_selective_loo.py"))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
