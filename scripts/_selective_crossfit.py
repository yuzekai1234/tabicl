"""Use the whole omitted bank for geometry and reserve no validation rows.

For study_selective_crossfit.py. Every alternative fits the metric, column
order and tree exactly once on U. Small logistic maps are fitted on K.
Cross-fitting is needed to keep each K label out of its own input. A single
combined dictionary can also pass labels indirectly via other examples;
those variants are diagnostics. Paired and independent folds prevent it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from _selective_anchor_refit import correct
from tabicl._model._anchor_calibration import RetrievalCalibration, _center
from tabicl._model._anchor_distinct import DistinctIndex, LeafMemory
from tabicl._model._anchor_exclusion import exclude_labels
from tabicl._model._anchor_metric import SupportMap
from tabicl._model._anchor_order import ConditionalOrder
from tabicl._model._axis_regions import column_scale_gain
from tabicl._model._metric import MetricMemory


# ---- One metric and one shallow reader on all of U
@dataclass
class Geometry:
    """A common partition fitted on every omitted row."""

    calibration: RetrievalCalibration
    order: ConditionalOrder
    tree: LeafMemory | None
    seed: int

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, y: Tensor, c: int, seed: int, budget: str, steps: int = 16) -> Geometry:
        """Train the geometry before revealing any active examples or labels."""
        rows = torch.arange(len(x), device=x.device)
        mapping = SupportMap.fit(x, "hybrid")
        memory = MetricMemory.fit(mapping.apply(x), y, c, seed, steps=steps)
        first = int(column_scale_gain(x, y, c, seed)[1].argmax())
        order = ConditionalOrder.fit(x, y, c, seed, first)
        source = RetrievalCalibration(memory, rows, first, rows[:0], x, y, mapping)
        tree = LeafMemory.fit(source, seed, budget, False, x.is_cuda) if budget != "none" else None
        return cls(source, order, tree, seed)

    @torch.no_grad()
    def design(
        self,
        features: Tensor,
        labels: Tensor,
        inside: Tensor,
        tree_terms: dict[str, Tensor],
    ) -> Tensor:
        """Compose terms on K and Q while excluding the exact row of each restored K."""
        g = self.calibration
        c, k = g.memory.classes, len(labels)
        x = torch.cat((g.x, features[inside]))
        y = torch.cat((g.y, labels[inside]))
        rows = torch.arange(len(x), device=x.device)
        index = DistinctIndex.build(
            replace(g, x=x, y=y, visible=rows), self.order, "unique", self.seed, False, inverted_min_keys=1,
        )
        use = torch.ones(len(features), device=x.device, dtype=torch.bool)
        use[inside] = False
        if len(features) <= k or (inside >= k).any():
            raise ValueError("Need separate active and query coordinates")
        count = torch.bincount(y.long(), minlength=c)
        outside = features[use]
        offset = _center((count.float() + 1.).log())
        public = index.terms(outside, offset.expand(len(outside), c))
        own = exclude_labels(index, rows[len(g.x):], labels[inside], count) if len(inside) else {}
        values = []
        for name, term in public.items():
            if name.startswith(("pool", "pair", "exact")):
                result = term.new_empty(len(features), c)
                result[use] = term
                if own:
                    result[inside] = own[name]
                values.append(result)
        values.extend(tree_terms.values())
        return torch.stack(values, dim=2)


# ---- Fit one shared class-equivariant logit map and regularized class offsets
@torch.no_grad()
def _calibrate(
    design: Tensor, labels: Tensor, u_count: Tensor, inside: Tensor, outside: Tensor, penalty: float = 24.,
) -> Tensor:
    """Every training label comes from inside. Q never supplies a label or a statistic."""
    k, c, b = len(labels), len(u_count), len(inside)
    train = labels[inside].long()
    # Estimate the full prior without looking at even one held-out K label.
    total = u_count.float() + torch.bincount(train, minlength=c).float() * (k / b)
    rows = torch.cat((inside, outside))
    x = design[rows] - design[inside].mean(0)
    offset = _center((total + 1.).log())
    basis = torch.eye(c, device=x.device) - 1. / c
    z = torch.cat((basis.expand(len(rows), -1, -1), x), dim=2)
    scores = offset.expand(len(rows), -1)
    return correct(scores, z, train, total, penalty)[b:]


RULES = ("original", "refit", "union", "fold", "separate", "paired", "pairedstrong", "split", "pairedall")


@torch.no_grad()
def variants(
    geometry: Geometry, target: Tensor, labels: Tensor,
) -> Iterator[tuple[str, Tensor]]:
    """Compare common, disjoint and paired K-label address sets under one class quota."""
    g, c = geometry.calibration, geometry.calibration.memory.classes
    k = len(labels)
    if not 2 <= k < len(target):
        raise ValueError("Need at least two active rows and one query")
    tree = geometry.tree.terms(target) if geometry.tree else {}
    u_count = torch.bincount(g.y.long(), minlength=c)
    gen = torch.Generator(device=target.device).manual_seed(geometry.seed + 143)
    halves = torch.randperm(k, generator=gen, device=target.device).tensor_split(2)
    rows = torch.arange(len(target), device=target.device)
    active, query = rows[:k], rows[k:]
    whole = geometry.design(target, labels, active, tree)
    # Upper controls. Leave-out votes protect individual rows directly but
    # other training coordinates can depend on those same labels.
    yield "union", _calibrate(whole, labels, u_count, active, rows)
    reference_q = _calibrate(whole, labels, u_count, active, query)
    empty = geometry.design(target, labels, active[:0], tree)
    first, second = halves
    total = ("fold", "separate", "paired", "pairedstrong")
    result = {name: target.new_zeros(len(target), c) for name in total}
    for source, held in ((first, second), (second, first)):
        predict = torch.cat((held, query))
        pair = geometry.design(target, labels, source, tree)
        for name, features, penalty in (
            ("fold", whole, 24.), ("separate", empty, 24.), ("paired", pair, 24.), ("pairedstrong", pair, 240.),
        ):
            prob = _calibrate(features, labels, u_count, source, predict, penalty)
            result[name][held] = prob[:len(held)]
            result[name][k:] += .5 * prob[len(held):]
    for name in total:
        yield name, result[name]
    # K uses only the opposite half; Q can read and calibrate on all K.
    yield "split", torch.cat((result["separate"][:k], reference_q))
    yield "pairedall", torch.cat((result["paired"][:k], reference_q))
