"""Identify the source of accuracy at fixed K, P, row IDs and query IDs.

    RUNNER=study_selective_attribution GPUS=2,3,4,5,6,7 bash scripts/study_selective.sh a124_attr \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 312 873 --selectors floor --balance_jobs
    python scripts/study_selective_fair.py --name a124_attr --summary st124_attr

Neural ablations share the support preprocessing. The active-only retrieval
control re-estimates its geometry on K. Permuted evidence instead preserves
the coordinates and changes only the locations of U labels. Full controls
pay for a second forward, shallow controls perform no deep computation.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_evidence as setup
import study_selective_fair as fair
from tabicl._model._anchor_calibration import RetrievalCalibration, _center, neighborhood_terms
from tabicl._model._anchor_equality import EqualRows, equality_group
from tabicl._model._anchor_frequency import input_group
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_metric import MetricReader
from tabicl._model._anchor_order import ConditionalOrder
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._axis_regions import column_scale_gain
from tabicl._model._tiled_context import tiled_logits


# ---- Change one path at a time
MODES = (
    "subset", "temp", "active", "output", "shallow", "shallowmask", "shallowprior",
    "axis", "axisraw", "shuffle", "shuffleraw", "density", "densityraw",
    "input", "both", "pair", "local", "pool", "delta", "novel", "shuffleout", "shuffleboth",
    "fulltemp", "fullpool", "fullboth",
)


def _plan(
    x: Tensor, y: Tensor, classes: int, k: int, seed: int, limit: int, selection: str,
) -> tuple[Tensor, Tensor]:
    rule = "guided" if selection == "floor" else selection
    minimum = 0 if selection == "guided" else 2048
    plan = AnchorPlan.build(x, y, classes, k, seed, limit, rule, minimum)
    return plan.ids, plan.probes


def _active(
    index: RetrievalCalibration, probes: Tensor, query: Tensor, scores: Tensor,
    seed: int, steps: int, representation: str,
) -> tuple[dict, dict]:
    ids, c, p = index.ids, index.memory.classes, len(probes)
    x, y = index.x[ids], index.y[ids]
    keys = torch.arange(len(y), device=x.device)
    metric = MetricReader.fit(x, y, c, keys, seed, representation, steps)
    first = int(column_scale_gain(x, y, c, seed)[1].argmax())
    order = ConditionalOrder.fit(x, y, c, seed, first)
    targets = torch.cat((index.x[probes], query))
    values = {"deep": _center(scores)}
    values.update(neighborhood_terms(scores, y, keys, metric.lookup(targets, True)))
    values.update(order.terms(x, y, targets, c))
    return {k: v[:p] for k, v in values.items()}, {k: v[p:] for k, v in values.items()}


def _inputs(
    source: RankGroups, permuted: Tensor, target: Tensor, k: int, width: int, seed: int,
) -> Iterator[tuple[str, Tensor]]:
    c = source.classes
    base = source.retrieve(target, k, width, "axis")
    bank = EqualRows.build(source.x, source.y, c, seed)
    shuffled = replace(source, y=permuted)
    shuffle = shuffled.retrieve(target, k, width, "axis")
    # Density and equal-address random codes provide side information with no U votes.
    density = source.retrieve(target, k, width, "code")
    both = base
    if bank.repeated >= .01:
        counts = bank.counts(target)
        other = EqualRows.build(source.x, permuted, c, seed).counts(target)
        density = torch.cat((density, input_group(equality_group(counts, "density"), k, width)), 2)
        shuffle = torch.cat((shuffle, input_group(equality_group(other), k, width)), 2)
        both = torch.cat((base, input_group(equality_group(counts), k, width)), 2)
    yield "axis", base
    yield "shuffle", shuffle
    yield "density", density
    yield "both", both


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k, p = len(y), clf.n_classes_, len(ids), len(probes)
    bank, query, truth = x[:n], x[n:], y[probes]
    depth = len(dense_cost["calls"])
    index = RetrievalCalibration.fit(bank, y, c, ids, probes, seed, args.adapt, True, args.representation)
    order = fair._order(index, seed)
    target = torch.cat((bank[ids], bank[probes], query))
    source = RankGroups.fit(bank, y, c, ids, probes, seed)
    omitted = _complement(torch.cat((ids, probes))[None], n)[0]
    gen = torch.Generator(device=x.device).manual_seed(seed + 7)
    mixed = y.clone()
    mixed[omitted] = y[omitted[torch.randperm(len(omitted), generator=gen, device=x.device)]]
    random = replace(index, y=mixed)
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1

    def run(extra: Tensor | None = None) -> Tensor:
        out = tiled_logits(clf.model_, target[None], y[ids][None], clf.inference_config_, c, args.encoder,
                           extra_groups=extra)
        return out[0].float() / clf.softmax_temperature

    def read(values: tuple[dict, dict], prefixes: tuple = fair.MIX) -> Tensor:
        return fair._read(values, truth, prefixes, args.penalty)

    def terms(scores: Tensor, permute: bool = False) -> tuple[dict, dict]:
        return fair._terms(random if permute else index, order, probes, query, scores[:p], scores[p:])

    scores, cost = ledger.measure(run)
    base = terms(scores)
    yield "subset", scores[p:], cost
    yield "temp", read(base, ("empty",)), cost
    yield "output", read(base), cost
    reduced = _active(index, probes, query, scores, seed, args.adapt, args.representation)
    yield "active", read(reduced, fair.POOL), cost
    prior = (torch.bincount(y[index.visible].long(), minlength=c) + 1.).log()
    constant = prior.expand_as(scores)
    simple = terms(constant)
    zero = fair._cost(depth=depth)
    yield "shallow", read(simple, fair.POOL), zero
    yield "shallowmask", read(simple), zero
    yield "shallowprior", read(simple, ("empty",)), zero

    for mode, extra in _inputs(source, mixed[omitted], target, k, width, seed):
        scores, cost = ledger.measure(lambda: run(extra))
        basis = terms(scores)
        yield mode, read(basis), cost
        yield "input" if mode == "both" else mode + "raw", scores[p:], cost
        if mode == "shuffle":
            yield "shuffleboth", read(terms(scores, True)), cost
        if mode == "both":
            yield "shuffleout", read(terms(scores, True)), cost
            for key, features in (("pair", ("pair",)), ("local", ("pool", "delta")), ("pool", fair.POOL),
                                  ("delta", ("pair", "delta")), ("novel", ("pair", "new"))):
                yield key, read(basis, features), cost

    v = index.visible
    holdout = torch.cat((bank[v], bank[probes]))
    calibration, extra = ledger.measure(lambda: setup._predict(clf, holdout, y[v], args.encoder))
    full_cost = fair._cost(dense_cost, extra, depth=depth)
    basis = fair._terms(index, order, probes, query, calibration, teacher)
    yield "fulltemp", read(basis, ("empty",)), full_cost
    yield "fullpool", read(basis, fair.POOL), full_cost
    yield "fullboth", read(basis), full_cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _plan)


def main() -> None:
    """Run label, geometry, deep, and enhanced-teacher controls."""
    p = anchor.parser(("floor", "guided", "sample", "impact"))
    p.set_defaults(selectors=["floor"])
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    p.add_argument("--representation", choices=["linear", "hybrid", "normal"], default="hybrid")
    args = p.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    anchor.evaluate(args, MODES, _outputs, (Path(__file__), Path(fair.__file__)))


if __name__ == "__main__":
    main()
