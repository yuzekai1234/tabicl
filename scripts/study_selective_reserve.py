"""Choose K from a larger candidate set by shallow leave-one-out scores.

    RUNNER=study_selective_reserve GPUS=3,4 bash scripts/study_selective.sh a175_candidates \
        --profiles 1/4 1/8 --sample_seeds 17 71 209 --encoder first --balance_jobs --limit 4096 --inner wide
    python scripts/study_selective_reserve.py --name a175_candidates --summary st175_candidates

Start with the same K as the class-floor policy. Return its reservation P
to the candidate pool, so every member is eligible for deep computation.
Fit the metric, ordering, trees and voting coefficients on the complement.
All rows are in the address book. Hold these statistics and the K label
histogram fixed when replacing candidates. Selection uses no query data.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
from _selective_quota_swaps import systematic
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_contrast import write_contrast
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_posterior import OmittedPrior, Pullback
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Class-conditional selection on a frozen set of candidate messages
RULES = ("initial", "sample", "spread", "ordered", "easy", "hard", "entropy", "stable", "uncertain", "diverse")
MODES = ("base", "raw", "shift", "dual")


def _top(labels: Tensor, ids: Tensor, scores: Tensor, classes: int) -> Tensor:
    """Maximize total score subject to exact per-class quotas."""
    quota = torch.bincount(labels[ids], minlength=classes)
    by_score = scores.argsort(descending=True, stable=True)
    order = by_score[labels[by_score].argsort(stable=True)]
    freq = torch.bincount(labels, minlength=classes)
    origin = (freq.cumsum(0) - freq)[labels[order]]
    take = torch.arange(len(labels), device=labels.device) - origin < quota[labels[order]]
    return order[take].sort().values


@torch.no_grad()
def _selections(
    labels: Tensor, logits: Tensor, k: int, seed: int, strength: float,
) -> dict[str, Tensor]:
    """Keep class counts fixed; vary the distribution of posterior reliability."""
    n, c = logits.shape
    if labels.shape != (n,) or not 0 < k < n or strength <= 0:
        raise ValueError("Invalid candidate population")
    ids = torch.arange(k, device=labels.device)
    gen = torch.Generator(device=labels.device).manual_seed(seed + 931)
    gumbel = -torch.empty(n, device=labels.device).exponential_(generator=gen).log()
    logp = logits.log_softmax(1)
    p = logp.exp()
    loss = -logp.gather(1, labels[:, None]).squeeze(1)
    entropy = -(p * logp).sum(1)
    # D-optimal design leverage in the C-dimensional posterior coordinates.
    z = p - p.mean(0)
    gram = z.T @ z
    gram.diagonal().add_(1.)
    leverage = (z * torch.linalg.solve_ex(gram, z.T).result.T).sum(1)
    names = {
        "sample": 0. * loss, "easy": -loss, "hard": loss, "entropy": entropy, "stable": -entropy,
        "uncertain": -(p.amax(1) - .5).abs(), "diverse": (1. + n * leverage).log(),
    }
    result = {
        "initial": ids,
        "spread": systematic(labels, ids, loss, seed, c),
        "ordered": systematic(labels, ids, entropy, seed, c),
    }
    for tag, scores in names.items():
        scaled = (scores - scores.mean()) / scores.std(correction=0).clamp_min(.001)
        result[tag] = _top(labels, ids, gumbel + strength * scaled.clamp(-3., 3.), c)
    return result


# ---- Cache only within a fixed table and trial, never between prediction tasks
def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    current = None
    selections = {}
    position = None
    prior = None
    candidates = None
    votes = None
    group = None
    cached_query = None

    def plan(
        x: Tensor, y: Tensor, c: int, k: int, seed: int, limit: int, selection: str,
    ) -> tuple[Tensor, Tensor]:
        nonlocal current, selections, position, prior, candidates, votes, group, cached_query
        if current != (seed, k):
            original = AnchorPlan.build(x, y, c, k, seed, limit, "guided", 2048)
            candidates = torch.cat((original.ids, original.probes))
            group = RankGroups.fit(x, y, c, original.ids, original.probes, seed, pairs=False)
            prior = OmittedPrior.fit(
                group.x, group.y, c, seed, args.inner, anchors=(x[candidates], y[candidates]), leave_one_out=True,
            )
            votes = prior.read(x[candidates], len(candidates))
            selections = _selections(y[candidates].long(), votes, k, seed, args.strength)
            base = torch.bincount(y[original.ids].long(), minlength=c)
            for field in selections.values():
                if not torch.equal(base, torch.bincount(y[candidates[field]].long(), minlength=c)):
                    raise ValueError("Inconsistent class quota")
            cached_query, current = None, (seed, k)
        position = selections[selection]
        ids = candidates[position]
        order = ids.argsort()
        position = position[order]
        return ids[order], ids[:0]

    def methods(
        options: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
        ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
    ) -> Iterator[tuple]:
        nonlocal cached_query
        n, c, k = len(y), clf.n_classes_, len(ids)
        target = torch.cat((x[ids], x[n:]))
        if not torch.equal(ids, candidates[position]) or len(probes):
            raise ValueError("Mismatched candidate lookup")
        if cached_query is None:
            cached_query = prior.read(x[n:])
        evidence = torch.cat((votes[position], cached_query))

        def logprior(labels: Tensor) -> Tensor:
            return _center((torch.bincount(labels.long(), minlength=c) + 1.).log())

        shift = logprior(y) - logprior(y[ids])
        corrected = cached_query + logprior(y) - logprior(group.y)
        col = clf.model_.col_embedder
        width = col.feature_group_size if col.feature_group else 1
        model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
        extra = next(a for tag, a in attribution._inputs(group, group.y, target, k, width, seed) if tag == "both")
        h = tiled_rows(
            clf.model_, target[None], y[ids][None], clf.inference_config_, options.encoder, extra_groups=extra,
        )[0]
        with torch.autocast(x.device.type, enabled=amp):
            active = model.prepare_repr_cache(h[None, :k].clone(), y[ids][None])[0]
        change = Pullback.fit(h[:k], evidence[:k]).message(h, evidence)

        def predict(gain: float) -> Tensor:
            z, test = write_contrast(active, h[k:], change, gain, gain)
            with torch.autocast(x.device.type, enabled=amp):
                return read_context(model, z[None], test[None], c)[0] / clf.softmax_temperature

        baseline, count = ledger.measure(lambda: predict(0.))
        yield "base", baseline, count
        scores, cost = ledger.measure(lambda: predict(options.gain))
        yield "raw", scores, cost
        yield "shift", scores + shift, cost
        yield "dual", .75 * (scores + shift) + .25 * corrected, cost

    return fair._outputs(args, batch, trials, methods, plan)


def main() -> None:
    """Compare equal class budgets and identical shallow features."""
    parser = anchor.parser(RULES)
    parser.set_defaults(selectors=list(RULES))
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--inner", choices=("deep", "wide", "low", "none"), default="wide")
    parser.add_argument("--gain", type=float, default=.5)
    parser.add_argument("--strength", type=float, default=.25)
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = (Path(__file__), Path(fair.__file__), Path(__file__).with_name("_selective_quota_swaps.py"))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
