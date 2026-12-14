"""Retrieve actual U rows with fixed-work probes of learned rank orders.

Use via study_selective_curve.py. The U metric determines routing columns,
the search is over rank codes, and the final vote is in the complete
weighted feature space. Probing never compares all K rows with all U rows.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from _selective_branch_pairs import PathMemory
from _selective_sorted_memory import SortedMemory
from tabicl._model._anchor_metric import SupportMap
from tabicl._model._anchor_ties import TiedRows
from tabicl._model._metric import MetricMemory


# ---- Interleave the ten high rank bits of up to six coordinates per view
PROBES = 32
VIEWS = 4
SCALES = (1, 4, 16, 64)
AXES = 6
BITS = 10


def _axes(precision: Tensor, local: Tensor) -> Tensor:
    if precision.ndim != 1 or not len(precision) or len(precision) % 2:
        raise ValueError("Expected a raw and a rank precision per column")
    weight = sum(precision.chunk(2))
    best = weight.argsort(descending=True, stable=True)
    width = min(AXES, len(best))
    positions = torch.arange(width, device=weight.device)
    # The strongest learned dimensions and a local coordinate remain
    # represented when the other orders cover additional dimensions.
    orders = [best[:width]]
    for j in range(1, VIEWS):
        start = (j - 1) * max(1, width - 1)
        leading = local[(j - 1) % len(local)]
        perm = best.roll(-start)
        # Swap the forced axis and the leading position without losing a column.
        perm = torch.where(perm == leading, perm[0], perm)
        row = torch.where(positions == 0, leading, perm[:width])
        orders.append(row.roll(j))
    return torch.stack(orders)


def _morton(rank: Tensor, axes: Tensor) -> Tensor:
    """One integer address per row per view. rank ranges from -sqrt(3) to sqrt(3)."""
    if rank.ndim != 2 or axes.ndim != 2 or not 1 <= axes.size(1) <= AXES or len(axes) != VIEWS:
        raise ValueError("Expected four sets of rank coordinates")
    coord = (rank.T[axes] * (0.5 / 3.**.5) + .5).clamp(0., 1.)
    offset = torch.arange(VIEWS, device=rank.device)[:, None, None] * .27182818
    q = (((coord + offset) % 1.) * (1 << BITS)).long().clamp(0, (1 << BITS) - 1)
    # The endpoints can share an address. This is a proposal only.
    weights = 1 << torch.arange(len(axes[0]), device=q.device)[:, None]
    result = q.new_zeros(len(axes), len(rank))
    for bit in range(BITS):
        digit = (((q >> bit) & 1) * weights).sum(1)
        result |= digit << (bit * axes.size(1))
    return result


def _candidates(code: Tensor, order: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """Return a multiplicity-free mask, including for small or constant tables."""
    if (code.shape != order.shape or code.ndim != 2 or len(code) != VIEWS or not code.size(1)
            or target.ndim != 2 or len(target) != VIEWS):
        raise ValueError("Incompatible search plan")
    size = min(PROBES, code.size(1))
    center = torch.searchsorted(code, target.contiguous())
    start = (center - size // 2).clamp(0, code.size(1) - size)
    ids = start[..., None] + torch.arange(size, device=code.device)
    rows = order.gather(1, ids.flatten(1)).reshape(VIEWS, target.size(1), size)
    rows = rows.transpose(0, 1).flatten(1).sort(dim=1).values
    mask = torch.ones_like(rows, dtype=torch.bool)
    mask[:, 1:] = rows[:, 1:] != rows[:, :-1]
    return rows, mask


# ---- Use the complete metric for at most 4 x 32 distinct addresses
@dataclass
class CurveIndex:
    """A U-fitted rank map and diagonal metric with bounded candidate refinement."""

    mapping: SupportMap
    mean: Tensor
    scale: Tensor
    bank: Tensor
    votes: Tensor
    axes: Tensor
    code: Tensor
    order: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, y: Tensor, classes: int, local: Tensor, seed: int, steps: int = 16,
    ) -> CurveIndex:
        """Fit all routes and representation weights using only the omitted partition."""
        if len(x) < 256 or not len(local) or x.ndim != 2 or y.shape != (len(x),):
            raise ValueError("Insufficient or mismatched U set")
        raw = x.float()
        mapping = SupportMap.fit(raw, "hybrid")
        z = mapping.apply(raw)
        metric = MetricMemory.fit(z, y, classes, seed, steps=steps)
        tied = TiedRows.build(raw, y, classes, torch.zeros_like(y, dtype=torch.bool), seed)
        axes = _axes(metric.precision, local)
        rank = z[tied.representative, x.size(1):]
        code, order = torch.sort(_morton(rank, axes), dim=1, stable=True)
        factor = metric.precision.sqrt()
        bank = metric.bank[tied.representative] * factor
        return cls(mapping, metric.mean, torch.stack((metric.scale, factor)), bank, tied.full, axes, code, order)

    @torch.no_grad()
    def _block(self, target: Tensor) -> Tensor:
        z = self.mapping.apply(target.float())
        code = _morton(z[:, target.size(1):], self.axes)
        ids, valid = _candidates(self.code, self.order, code)
        scale, factor = self.scale
        query = ((z - self.mean) / scale).clamp(-6, 6) * factor
        dist = (self.bank[ids] - query[:, None]).square().sum(2).masked_fill_(~valid, torch.inf)
        closest = torch.argsort(dist, dim=1, stable=True)[:, :SCALES[-1]]
        mass = self.votes[ids.gather(1, closest)] * valid.gather(1, closest)[..., None]
        index = ids.new_tensor(SCALES).clamp_max(mass.size(1)) - 1
        raw = (mass.cumsum(1).index_select(1, index) + 1. / self.votes.size(1)).log()
        return (raw - raw.mean(2, keepdim=True)).transpose(1, 2)

    def read(self, target: Tensor) -> Tensor:
        """Return log votes and clip peak work space for wide feature matrices."""
        if target.ndim != 2 or not len(target) or target.size(1) * 2 != self.bank.size(1):
            raise ValueError("Incompatible query")
        block = max(1, min(8192, (1 << 24) // (self.bank.size(1) * VIEWS * PROBES)))
        return torch.cat([self._block(chunk) for chunk in target.split(block)])

    def tensors(self) -> list[Tensor]:
        """Report fitted storage for estimator accounting."""
        return self.mapping.tensors() + [self.mean, self.scale, self.bank, self.votes, self.axes, self.code, self.order]


@dataclass
class CurveMemory:
    """Join local multivariate neighborhoods to a fixed U-only feature family."""

    base: SortedMemory | PathMemory
    index: CurveIndex

    @property
    def prefix(self) -> Tensor:
        return self.base.prefix

    @property
    def prior(self) -> Tensor:
        return self.base.prior

    @property
    def width(self) -> int:
        return self.base.width + len(SCALES)

    def read(self, target: Tensor) -> Tensor:
        """Address the same U evidence independently for each K or query row."""
        return torch.cat((self.base.read(target), self.index.read(target)), -1)

    def tensors(self) -> list[Tensor]:
        """Return all arrays retained after the fit."""
        return self.base.tensors() + self.index.tensors()
