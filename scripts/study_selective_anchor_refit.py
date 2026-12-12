"""Use only K-label moments to correct residual calibration of the shallow output.

    RUNNER=study_selective_anchor_refit GPUS=4,5,6,7 bash scripts/study_selective.sh a194_refit \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_anchor_refit.py --name a194_refit --summary st194_refit

Keep one original row write and one set of deep predictions. Fit any extra
coefficients on the training supports after constructing the one-bank prior.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
from _selective_anchor_refit import RULES, variants
from study_selective_label_source import _verify
from study_selective_loo import POINTS, _choose, _view
from tabicl._model._anchor_policy import AnchorPlan
from tabicl.selective import AnchorClassifier


MODES = tuple(tag for key in RULES for tag in (key + "dual", key + "half", "shallow" + key, "full" + key))


# ---- Measure all calls and reuse only the shared experimental factors
def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, k = len(y), len(ids)
    query = x[n:]
    target = torch.cat((x[ids], query))
    if len(probes) or args.encoder != "first":
        raise ValueError("Use the production AMP policy with zero probe slots")

    def fit(labels: Tensor) -> AnchorClassifier:
        estimator = AnchorClassifier(
            model_path=anchor.OFFICIAL, active_rows=k, probe_rows=args.limit, feature_groups="repeats",
            min_class_rows=2048, readout="direct", row_memory="wide", cross_read="loo", prior_shift="both",
            preprocessing="codes", encoder="first", sample_seed=seed, device="cuda:0", use_amp=True, blend=.25,
        )
        plan = AnchorPlan(ids, probes, None, "fixed", None)
        return estimator._fit_view(clf, args.encoder, x[:n], labels, plan)

    student = fit(y)
    (logits, prior), cost = ledger.measure(lambda: student._forward(query))
    deep = logits + student.shift_
    for rule, scores in variants(student.posterior_, target, student.shallow_shift_):
        if rule == "raw":
            torch.testing.assert_close(scores, prior, atol=0, rtol=0)
        yield rule + "dual", .75 * deep + .25 * scores, cost
        yield rule + "half", .5 * deep + .5 * scores, cost
        yield "shallow" + rule, scores, fair._cost(depth=len(dense_cost["calls"]))
        yield "full" + rule, .75 * teacher + .25 * scores, dense_cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose, _view)


def main() -> None:
    """Run paired controls or verify the number of real rows seen by each layer."""
    parser = anchor.parser(POINTS)
    parser.set_defaults(selectors=["sample"], encoder="first")
    parser.add_argument("--limit", type=int, default=4096)
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary, _verify)
        return
    extra = ("_selective_anchor_refit.py", "study_selective_loo.py", "study_selective_label_source.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(n) for n in extra))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
