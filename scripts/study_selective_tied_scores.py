"""Isolate tied-address effects on scalar evidence and pre-ICL row writes.

    RUNNER=study_selective_tied_scores GPUS=4,5,6,7 bash scripts/study_selective.sh a192_address \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_tied_scores.py --name a192_address --summary st192_address

IDs, labels, columns, column-derived features, rank windows' axes, metric
and fitted readout are fixed. The fixed mixture always uses the original Q
values in the last layer. The matched mixture uses its own modified ones.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
from _selective_tied_scores import RULES, alternatives
from study_selective_loo import POINTS, _choose, _view
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_posterior import RowMessage
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


MODES = tuple(rule + suffix for rule in RULES for suffix in ("raw", "shift", "fixed", "dual", "only"))


# ---- Measure all calls and reuse only the shared experimental factors
def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k = len(y), clf.n_classes_, len(ids)
    query = x[n:]
    target = torch.cat((x[ids], query))
    model, config = clf.model_.icl_predictor, clf.inference_config_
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

    def encode(extra: Tensor | None) -> Tensor:
        return tiled_rows(clf.model_, target[None], y[ids][None], config, args.encoder, extra_groups=extra)

    def predict(h: Tensor, delta: Tensor | None = None) -> tuple[Tensor, dict]:
        def forward() -> Tensor:
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                active = model.prepare_repr_cache(h[:, :k].clone(), y[ids][None])
                test = h[:, k:]
                if delta is not None:
                    active = (active.float() + delta[:, :k]).to(active.dtype)
                    test = (test.float() + delta[:, k:]).to(test.dtype)
                return read_context(model, active, test, c)[0].float() / clf.softmax_temperature

        return ledger.measure(forward)

    student = fit(y)
    h = encode(student._extra(target))
    original = student._message(target, k).scores
    baseline, base_cost = predict(h)
    for rule, scores in alternatives(student.posterior_, target):
        if rule == "original":
            torch.testing.assert_close(scores, original, atol=0, rtol=0)
        output, cost = predict(h, RowMessage(scores, k, .5)(h))
        yield rule + "raw", output, cost
        yield rule + "shift", output + student.shift_, cost
        yield rule + "fixed", student._correct(query, output, original[k:]), cost
        yield rule + "dual", student._correct(query, output, scores[k:]), cost
        yield rule + "only", student._correct(query, baseline, scores[k:]), base_cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose, _view)


def main() -> None:
    """Run paired controls or verify the number of real rows seen by each layer."""
    parser = anchor.parser(POINTS)
    parser.set_defaults(selectors=["sample"], encoder="first")
    parser.add_argument("--limit", type=int, default=4096)
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    extra = ("_selective_tied_scores.py", "_selective_tied_address.py", "study_selective_loo.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(n) for n in extra))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
