"""Greedy residual trees for shallow lookup of labels outside the active context.

A tree defines one address per real row. Each leaf stores a regularized
Newton correction for every class. The next tree indexes remaining error,
so well-explained rows have less influence on its decisions. A bounded
subsample chooses the tests. Every row of U contributes to each leaf fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_calibration import _center


# ---- Histogram search
_UNITS = 1 << 16


def _fixed(terms: Tensor, count: int) -> Tensor:
    """Encode gradients and diagonal curvatures, each with absolute value at most one."""
    # Signed 32-bit atomics suffice while count * 2**16 < 2**31.
    dtype = torch.int32 if count < (1 << 15) else torch.int64
    return (terms * _UNITS).round().to(dtype)


def _aggregate(residual: Tensor, address: Tensor, leaves: int, stable: bool) -> Tensor:
    """Sum leaf statistics with optional order-independent integer accumulation."""
    values = _fixed(residual, len(residual)) if stable else residual
    totals = values.new_zeros(leaves, values.size(1)).index_add_(0, address, values)
    return totals.float() / _UNITS if stable else totals


def _digits(x: Tensor, boundaries: Tensor) -> Tensor:
    return torch.searchsorted(boundaries, x.T.contiguous()).T.contiguous()


def _split(
    digits: Tensor,
    address: Tensor,
    residual: Tensor,
    nodes: int,
    bins: int,
    ridge: float,
    stable: bool = False,
) -> tuple[Tensor, Tensor]:
    """Maximize the sum of the two child Newton gains, separately for each node."""
    # Each candidate tests the same column in all nodes, with a different
    # threshold in each. The score of the unsplit node is constant.
    d, sample = digits.shape
    channels = residual.size(0)
    cells = nodes * bins
    columns = torch.arange(d, device=digits.device)
    indices = digits + (address * bins)[None] + (columns * cells)[:, None]
    if stable:
        residual = _fixed(residual, sample)
    vectors = residual.new_zeros(channels, d * cells)
    indices = indices.reshape(1, d * sample).expand(channels, -1)
    values = residual[:, None].expand(-1, d, -1).reshape(channels, d * sample)
    vectors.scatter_add_(1, indices, values)
    table = vectors.reshape(channels, d, nodes, bins).cumsum(-1, dtype=vectors.dtype)
    if stable:
        table = table.float() / _UNITS
    left = table[..., :-1]
    right = table[..., -1:] - left

    def gain(stats: Tensor) -> Tensor:
        g, h = stats.chunk(2)
        return (g.square() / (h.clamp_min(0.) + ridge)).sum(0)

    best = (gain(left) + gain(right)).transpose(0, 1).reshape(nodes, -1).argmax(1)
    return best // (bins - 1), best % (bins - 1)


def _step(z: Tensor, leaf: Tensor, column: Tensor, threshold: Tensor, rows: Tensor) -> Tensor:
    """Route a batch to its next leaf, with smaller feature values going left."""
    return leaf * 2 + (z[rows, column[leaf]] > threshold[leaf])


# ---- A support-fitted table of leaf corrections
@dataclass
class ResidualTables:
    """Histogram tree addresses and cumulative logits from a disjoint bank."""

    cuts: Tensor
    columns: Tensor
    thresholds: Tensor
    tables: Tensor
    bias: Tensor
    stages: tuple[int, ...]

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        x: Tensor,
        y: Tensor,
        classes: int,
        seed: int,
        stages: tuple[int, ...] = (4, 12, 32),
        depth: int = 5,
        bins: int = 32,
        candidates: int = 16,
        sample: int = 8192,
        ridge: float = 3.,
        rate: float = .35,
        shuffle: bool = False,
        stable: bool = False,
    ) -> ResidualTables:
        """Fit a bounded number of shallow trees on U with no access to K, P or Q."""
        if (x.ndim != 2 or len(x) < 4 or not x.size(1) or y.shape != (len(x),) or not 2 <= classes <= 10
                or not 1 <= depth <= 10 or not 2 <= bins <= 256 or not 0 < rate <= 1 or ridge <= 0
                or not stages or list(stages) != sorted(set(stages)) or stages[0] < 1 or stages[-1] > 512
                or sample < 4 or candidates < 1):
            raise ValueError("Invalid residual lookup settings")
        n, d = x.shape
        total, leaves = stages[-1], 1 << depth
        sample, candidates = min(sample, n), min(candidates, d)
        if 2 * classes * candidates * max(sample, bins * leaves // 2) > 1 << 25:
            raise ValueError("Histogram workspace budget exceeded")
        device = x.device
        g = torch.Generator(device=device).manual_seed(seed + 9109)
        x, y = x.float(), y.long()
        if shuffle:
            other = torch.Generator(device=device).manual_seed(seed + 9113)
            y = y[torch.randperm(n, generator=other, device=device)]
        prior = torch.bincount(y, minlength=classes).float() + 1.
        bias = _center(prior.log())
        target = F.one_hot(y, classes).float()
        scores = bias.expand(n, -1).clone()
        # Quantiles need only a single support sort. Repeated cuts are legal.
        pos = (torch.arange(1, bins, device=device) * n // bins - 1).clamp_min(0)
        cuts = x.T.contiguous().sort().values[:, pos].contiguous()
        z = _digits(x, cuts)
        columns = z.new_zeros(total, leaves - 1)
        thresholds = torch.zeros_like(columns)
        tables = x.new_zeros(total, leaves, classes)
        rows = torch.arange(n, device=device)
        for i in range(total):
            fit = rows if sample == n else torch.randperm(n, generator=g, device=device)[:sample]
            prob = scores.softmax(1)
            residual = torch.cat((target - prob, prob * (1. - prob)), dim=1)
            small = residual[fit].T.contiguous()
            digits = z[fit].T.contiguous()
            leaf = z.new_zeros(n)
            for level in range(depth):
                nodes = 1 << level
                if d > candidates:
                    ix = torch.randperm(d, device=device, generator=g)[:candidates]
                    search = digits[ix]
                else:
                    ix, search = None, digits
                axis, value = _split(search, leaf[fit], small, nodes, bins, ridge, stable)
                if ix is not None:
                    axis = ix[axis]
                region = slice(nodes - 1, 2 * nodes - 1)
                columns[i, region], thresholds[i, region] = axis, value
                leaf = _step(z, leaf, axis, value, rows)
            grad, hess = _aggregate(residual, leaf, leaves, stable).chunk(2, dim=1)
            update = _center((grad / (hess + ridge)).clamp(-4., 4.)) * (rate * (classes - 1) / classes)
            scores.add_(update[leaf])
            tables[i] = update
        return cls(cuts, columns, thresholds, tables, bias, stages)

    @torch.no_grad()
    def retrieve(self, x: Tensor) -> Tensor:
        """Return class evidence accumulated up to each requested number of lookups."""
        if (x.ndim != 2 or not len(x) or x.size(1) != len(self.cuts) or x.device != self.cuts.device):
            raise ValueError("Expected feature rows matching the fitted bank")
        trees, leaves, classes = self.tables.shape
        ids = torch.arange(trees, device=x.device)[:, None]
        step = max(1, (1 << 22) // (classes * trees))
        result = []
        for part in x.float().split(step):
            z = _digits(part, self.cuts)
            rows = torch.arange(len(part), device=x.device)[None]
            address = z.new_zeros(trees, len(part))
            for level in range(leaves.bit_length() - 1):
                slot = (1 << level) - 1 + address
                digit = z[rows, self.columns[ids, slot]]
                address = address * 2 + (digit > self.thresholds[ids, slot])
            votes = self.tables[ids, address].cumsum(0)
            result.append(torch.stack([votes[j - 1] + self.bias for j in self.stages], -1))
        return torch.cat(result)

    def tensors(self) -> list[Tensor]:
        """Return deployed device tensors and exclude fit-only histogram workspaces."""
        return [self.cuts, self.columns, self.thresholds, self.tables, self.bias]
