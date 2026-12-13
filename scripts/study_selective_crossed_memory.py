"""Cross the source of the input correction with the source of the output blend.

    python scripts/study_selective_crossed_memory.py --name a275_dev --devices 3 --development --sample_seeds 17 71 209 --execute
    python scripts/study_selective_crossed_memory.py --name a275_dev --summary crossed_275_dev --trace a220_trace

Exploratory experiment motivated by the negative interaction in a273.
Use equal disjoint halves of U. The two readers share K, the fold ordering,
the original K representation, its neural labels and the query features.
No added column group crosses the interventions. Report both directions.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_paired_run import launch
from tabicl._model._anchor_fold import FoldPrior
from tabicl._model._anchor_posterior import RowMessage
import study_selective_anchor as anchor
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


SHARED = ("only", "baredual")
RULES = SHARED + ("prioronly", "fullwrite", "latea", "lateb", "writea", "writeb",
                  "aa", "ab", "ba", "bb", "af", "bf", "fa", "fb")


# ---- No selection based on performance or support labels
def _parts(u: int, device: torch.device, seed: int) -> tuple[Tensor, Tensor]:
    if u < 512:
        raise ValueError("Need two equal shallow fits")
    rng = torch.Generator(device=device).manual_seed(seed + 9529)
    ids = torch.randperm(u, generator=rng, device=device)
    side = u // 2
    return ids[:side].sort().values, ids[side:2 * side].sort().values


def _angle(first: Tensor, second: Tensor) -> float:
    if first.ndim != 2 or first.shape != second.shape:
        raise ValueError("Expect two logit matrices of equal size")
    a, b = (x.float() - x.float().mean(1, keepdim=True) for x in (first, second))
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1.e-12))


def _grid(deep: dict, scores: dict) -> Iterator[tuple[str, Tensor]]:
    for name, left, right in (
        ("prioronly", "o", None), ("fullwrite", "f", None), ("only", "o", "f"), ("baredual", "f", "f"),
        ("latea", "o", "a"), ("lateb", "o", "b"), ("writea", "a", None), ("writeb", "b", None),
    ):
        yield name, deep[left] if right is None else .75 * deep[left] + .25 * scores[right]
    for tag in ("aa", "ab", "ba", "bb", "af", "bf", "fa", "fb"):
        yield tag, .75 * deep[tag[0]] + .25 * scores[tag[1]]


# ---- Run each neural intervention once, measure the shared cost of its output controls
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

    labels = y[ids][None]
    student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    message = student._message(target, k)
    omitted = student.groups_
    split = _parts(len(omitted.x), ids.device, seed)
    messages = {"f": message}
    for name, subset in zip(("a", "b"), split):
        fitted = FoldPrior.fit(
            omitted.x[subset], omitted.y[subset], c, seed, "wide", student.metric_steps,
            (target[:k], labels[0]),
        )
        if not torch.equal(message.fold_order, fitted.order):
            raise ValueError("Changed receiver folds")
        messages[name] = RowMessage(fitted.read(target, k), k, .5, fold_order=fitted.order)
        del fitted
    h = tiled_rows(clf.model_, target[None], labels, config, args.encoder)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        active = model.prepare_repr_cache(h[:, :k].clone(), labels)
    scores = {name: msg.scores[k:] for name, msg in messages.items()}
    deep, costs = {}, {}
    for key in ("o", "a", "b", "f"):
        delta = messages[key](h) if key != "o" else None

        def forward() -> Tensor:
            a, q = active, h[:, k:]
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                if delta is not None:
                    a = (a.float() + delta[:, :k]).to(a.dtype)
                    q = (q.float() + delta[:, k:]).to(q.dtype)
                return read_context(model, a, q, c)[0].float() / clf.softmax_temperature

        raw, costs[key] = ledger.measure(forward)
        deep[key] = raw + student.shift_
    if any(cost != costs["o"] for cost in costs.values()):
        raise ValueError("Deeper arm computed more than one K context")
    geometry = dict(half=len(split[0]), omitted=len(omitted.x),
                    response=_angle(deep["a"] - deep["b"], scores["a"] - scores["b"]),
                    shared_score=_angle(scores["a"], scores["b"]))
    for name, prediction in _grid(deep, scores):
        yield name, prediction, costs["o"], geometry


if __name__ == "__main__":
    launch(__file__, _methods, RULES, SHARED, refs=(*SHARED, "prioronly"))
