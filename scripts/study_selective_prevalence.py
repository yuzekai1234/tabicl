"""Calibrate the shallow class offsets without any additional deep rows.

    RUNNER=study_selective_prevalence GPUS=3,4,5,6,7 bash scripts/study_selective.sh a171_count \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors guided floor --encoder first --balance_jobs
    python scripts/study_selective_prevalence.py --name a171_count --summary st171_count

All K labels are used in the neural model. Each offset on the shallow
scores is fitted using the opposite-half predictions on K. No validation
query features, logits or labels influence the offsets. Compare geometric
and arithmetic mixtures on the same K, evidence and neural logits.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
from study_selective_dual_share import SHARE
from study_selective_probe_free import _choose
from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_posterior import OmittedPrior, Pullback
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Exposure-weighted intercept on out-of-fold active logits
OFFSETS = ("plain", "fit", "part", "rate", "count", "sample", "match")
MODES = ("raw", "shift", "partial", "base") + tuple("shallow" + name for name in OFFSETS) + tuple(
    name + key for name in OFFSETS for key in (
        "log", "prob", "half", "third", "mid", "base",
    )
)


@torch.no_grad()
def _match(scores: Tensor, labels: Tensor, total: Tensor, penalty: float, weighted: bool) -> Tensor:
    """Estimate target-prior intercepts using only the labelled K prefix."""
    if (scores.shape != (len(labels), len(total)) or penalty <= 0 or not len(labels)):
        raise ValueError("Expected active scores and nonzero damping")
    c = len(total)
    all_count = total.float() + 1.
    kept = torch.bincount(labels.long(), minlength=c).float() + 1.
    weights = (all_count / kept)[labels.long()] if weighted else torch.ones_like(scores[:, 0])
    weights = weights / weights.mean()
    target = F.one_hot(labels.long(), c).float()
    shift = torch.zeros_like(kept)
    eye = torch.eye(c, device=scores.device)
    for _ in range(8):
        probability = (scores + shift).softmax(1)
        w = probability * weights[:, None]
        gradient = w.sum(0) - (target * weights[:, None]).sum(0) + penalty * shift
        hessian = w.sum(0).diag() - w.T @ probability + penalty * eye
        delta = torch.linalg.solve_ex(hessian, gradient).result
        shift = _center(shift - delta / delta.abs().amax().clamp_min(1.))
    if not weighted:
        shift = shift + _center((all_count / kept).log())
    return shift


# ---- Original neural labels and exactly K+Q row positions
def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k = len(y), clf.n_classes_, len(ids)
    bank, query = x[:n], x[n:]
    source = RankGroups.fit(bank, y, c, ids, probes, seed, pairs=False)
    if len(probes) or len(source.y) + k != n:
        raise ValueError("Every non-active row must be available to the input memory")
    target = torch.cat((bank[ids], query))

    def logprior(values: Tensor) -> Tensor:
        return _center((torch.bincount(values.long(), minlength=c) + 1.).log())

    shift = logprior(y) - logprior(y[ids])
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")
    h = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra)[0]
    with torch.autocast(x.device.type, enabled=amp):
        active = model.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]

    def predict(z: Tensor, test: Tensor) -> tuple[Tensor, dict]:
        def run() -> Tensor:
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature
        return ledger.measure(run)

    base, base_cost = predict(active, h[k:])
    yield "base", base + shift, base_cost
    prior = OmittedPrior.fit(source.x, source.y, c, seed, args.inner, anchors=(target[:k], y[ids]))
    evidence = prior.read(target, k)
    change = Pullback.fit(h[:k], evidence[:k]).message(h, evidence)
    scores, cost = predict(*write_contrast(active, h[k:], change, args.gain, args.gain))
    yield "raw", scores, cost
    yield "shift", scores + shift, cost
    yield "partial", scores + .5 * shift, cost
    total = torch.bincount(y.long(), minlength=c)
    q = evidence[k:]
    bias = logprior(y) - logprior(source.y[prior.fit_ids])
    rate = logprior(y) - logprior(source.y)
    adjustments = {
        "plain": 0., "fit": bias, "part": .5 * bias, "rate": rate,
        "count": _match(evidence[:k], y[ids], total, 24., True),
        "sample": _match(evidence[:k], y[ids], total, 24., False),
        "match": _match(evidence[:k], y[ids], total, 1., True),
    }
    empty = fair._cost(depth=len(dense_cost["calls"]))
    for tag, value in adjustments.items():
        corrected = q + value
        deep = scores + shift
        yield "shallow" + tag, corrected, empty
        yield tag + "log", .75 * deep + .25 * corrected, cost
        yield tag + "half", .75 * (scores + .5 * shift) + .25 * corrected, cost
        yield tag + "third", (2. * deep + corrected) / 3., cost
        yield tag + "mid", .5 * (deep + corrected), cost
        yield tag + "base", .75 * (base + shift) + .25 * corrected, base_cost
        probability = .75 * deep.softmax(1) + .25 * corrected.softmax(1)
        yield tag + "prob", probability.clamp_min(1e-20).log(), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose)


def _verify(record: dict, n: int, q: int, k: int) -> dict:
    """Require zero neural work for the teacher-only control, with the same active IDs."""
    if record["role"] == "shallow":
        if k or record["probes"] or not record["calls"] or any(
            sum(abs(v) for v in record[key]) for key in ("calls", "support", "query", "summary", "pairs", "query_pairs")
        ):
            raise ValueError("Unexpected neural work in shallow control")
        return dict(layers=len(record["calls"]), updates=0, summaries=0, calls=0, query_updates=0,
                    fraction=0., calibration_updates=0, state_ratio=0., total_pairs=0., pair_ratio=0., query_ratio=0.)
    return anchor._verify(record, n, q, k)


def main() -> None:
    """Compare confidence and class corrections on identical active rows."""
    parser = anchor.parser(tuple(SHARE))
    parser.set_defaults(selectors=["guided", "floor"])
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--inner", choices=("deep", "wide", "low", "none"), default="wide")
    parser.add_argument("--gain", type=float, default=.5)
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary, _verify)
        return
    extra_files = ("study_selective_dual_share.py", "study_selective_probe_free.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(p) for p in extra_files))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
