"""Read a disjoint omitted row bank into groups consumed by the pretrained column encoder.

Raw TabICL groups are formed first. Each additional group is one vector per
class (one contrast for binary targets) containing several ordered evidence
scales. Every token corresponds to a column group on an existing row. No new
support positions, attention masks, deep labels or learned weights are added.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ._anchor_calibration import _rank_terms
from ._anchor_memory import _complement
from ._anchor_order import ConditionalOrder
from ._axis_regions import column_scale_gain
from ._rank_memory import _bounds


# ---- Disjoint, training-only source
@dataclass
class RankGroups:
    """An input feature source whose values never depend on anchor or probe labels."""

    x: Tensor
    y: Tensor
    classes: int
    order: ConditionalOrder
    seed: int

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, y: Tensor, classes: int, ids: Tensor, probes: Tensor, seed: int,
        pairs: bool = True,
    ) -> RankGroups:
        """Fit only on U = supports minus K anchors and P calibration queries."""
        used = torch.cat((ids, probes))
        if (len(used) >= len(y) or used.unique().numel() != len(used) or not len(ids)
                or x.ndim != 2 or y.shape != (len(x),)):
            raise ValueError("Need disjoint anchors, calibration and a nonempty remaining bank")
        rows = _complement(used[None], len(y))[0]
        x, y = x[rows], y[rows]
        first = int(column_scale_gain(x, y, classes, seed)[1].argmax())
        # In axis-only mode the second order would never be queried. Use
        # the first feature for both slots and give the extra order no gain.
        order = ConditionalOrder.fit(x, y, classes, seed, first) if pairs else ConditionalOrder(first, first, 0., 0.)
        return cls(x, y, classes, order, seed)

    @torch.no_grad()
    def retrieve(self, x: Tensor, k: int, width: int, mode: str) -> Tensor:
        """Form K-normalized local evidence for existing K, P and Q rows."""
        data = self.features(x, width, mode)
        return GroupScale.fit(data, k).transform(data)

    @torch.no_grad()
    def features(self, x: Tensor, width: int, mode: str) -> Tensor:
        """Read local votes without standardizing on production queries."""
        if not len(x) or width < 1:
            raise ValueError("Invalid group or context shape")
        y = self.y
        gen = torch.Generator(device=x.device).manual_seed(self.seed + 7)
        if mode == "shuffle":
            y = y[torch.randperm(len(y), generator=gen, device=y.device)]
        c = self.classes if self.classes > 2 else 1
        if mode == "zero":
            return x.new_zeros(len(x), c, width)
        if mode == "code":
            j = self.order.first
            values = self.x[:, j].reshape(1, -1).contiguous().sort().values
            left, right = _bounds(values, x[:, j:j + 1])
            random = torch.randn(2 * len(self.x) + 1, c, width, generator=gen, device=x.device)
            data = random[(left + right)[0]]
        else:
            if mode in ("axis", "shuffle"):
                terms = _rank_terms(self.x, y, x, self.classes, self.order.first)
            elif mode == "pair":
                terms = self.order.terms(self.x, y, x, self.classes)
            elif mode == "joint":
                axis = _rank_terms(self.x, y, x, self.classes, self.order.first)
                pair = self.order.terms(self.x, y, x, self.classes)
                terms = {"a": axis["axis8"], "b": axis["axis32"], "p": pair["pair8"], "q": pair["pair32"]}
            else:
                raise ValueError("Unknown grouping rule")
            values = list(terms.values())
            data = torch.stack([values[i % len(values)][:, -c:] for i in range(width)], -1)
        return data


@dataclass
class GroupScale:
    """Normalization shared across predictions, fitted only on the K real rows."""

    mean: Tensor
    scale: Tensor

    @classmethod
    def fit(cls, data: Tensor, k: int) -> GroupScale:
        """Estimate the population mean and scale on the active prefix."""
        if data.ndim != 3 or not 0 < k <= len(data):
            raise ValueError("Invalid group or context shape")
        std, mean = torch.std_mean(data[:k], dim=0, correction=0)
        return cls(mean, std.clamp_min(1e-4))

    def transform(self, data: Tensor) -> Tensor:
        """Return clipped feature groups with a single view dimension."""
        return ((data - self.mean) / self.scale).clamp(-6, 6)[None]
