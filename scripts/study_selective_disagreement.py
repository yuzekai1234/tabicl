"""Do extra disagreement coordinates improve the same K-row model?

    RUNNER=study_selective_disagreement GPUS=4,5,6,7 bash scripts/study_selective.sh a198_disagreement \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_disagreement.py --name a198_disagreement --summary st198_disagreement

Every arm retains the original shallow predictor and end-of-network mixture.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
from _selective_anchor_refit import _terms
from _selective_disagreement import RULES, family_signals, writes
from study_selective_loo import POINTS, _choose, _view
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_posterior import RowMessage
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


MODES = tuple(rule + suffix for rule in RULES for suffix in ("raw", "shift", "dual"))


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
    prior = student.posterior_
    design, _, _ = _terms(prior, target)
    scores = design @ prior.reader.weights
    signals = family_signals(design, prior.reader.names, prior.reader.weights)
    torch.testing.assert_close(signals.sum(2), scores, rtol=1e-4, atol=1e-4)
    for name, delta in writes(h[0].float(), scores, signals, design * prior.reader.weights, k, seed):
        if name == "base":
            torch.testing.assert_close(delta[None], RowMessage(scores, k, .5)(h), rtol=0, atol=0)
        output, cost = predict(h, delta[None])
        yield name + "raw", output, cost
        yield name + "shift", output + student.shift_, cost
        yield name + "dual", student._correct(query, output, scores[k:]), cost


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
    extra = ("_selective_disagreement.py", "_selective_anchor_refit.py", "study_selective_loo.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(n) for n in extra))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
