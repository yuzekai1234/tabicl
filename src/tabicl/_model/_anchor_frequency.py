"""Compress disjoint support rows into globally selected joint frequency tables.

Each of H lookups follows a sequence of up to four columns and obtains
support class counts at every prefix. Unlike a single rank key, this can
condition on interactions. Ties share a bin. No K-by-N similarities are
evaluated. The same tables can supply additional input groups on K real
supports and new rows, or a late readout with identical information.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

from ._anchor_calibration import _center
from ._anchor_groups import GroupScale
from ._axis_regions import column_scale_gain


# ---- Choose the axes and bucket boundaries from the omitted bank
def _paths(x: Tensor, gain: Tensor, heads: int, depth: int, bins: int, seed: int) -> tuple[Tensor, Tensor]:
    gen = torch.Generator(device=x.device).manual_seed(seed + 413)
    n, d = x.shape
    # Unequal probability sampling without replacement. Keep a uniform
    # component for weak marginal effects, including pure interactions.
    weight = gain.clamp_min(0).sqrt()
    weight = .8 * weight / weight.sum().clamp_min(1e-6) + .2 / d
    u = torch.rand(heads, d, generator=gen, device=x.device).clamp_min(1e-8)
    axes = (-u.log() / weight).topk(depth, largest=False).indices.T.contiguous()
    jitter = torch.rand(depth, heads, bins - 1, generator=gen, device=x.device) - .5
    rank = torch.arange(1, bins, device=x.device) + jitter
    positions = (n * rank / bins).long().clamp_max(n - 1)
    sorted_x = x.T.contiguous().sort(1).values
    return axes, sorted_x[axes[:, :, None], positions].contiguous()


def _digits(x: Tensor, axes: Tensor, cuts: Tensor) -> Iterator[Tensor]:
    """Yield one new joint address per prefix without a bank-by-target product."""
    code = 0
    for cols, thresholds in zip(axes, cuts):
        values = x.T.index_select(0, cols).contiguous()
        digit = torch.searchsorted(thresholds, values)
        code = code * (thresholds.size(1) + 1) + digit
        yield code


@dataclass
class FrequencyMemory:
    """Support-only multi-column memory with a bounded number of bins.

    There is one small table per head and prefix. Reusing the same
    addresses with shuffled labels controls for extra feature dimensions
    and exposure to category identity through shared bucket membership.
    """

    axes: Tensor
    cuts: Tensor
    tables: list[Tensor]
    prior: Tensor
    features: int

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        x: Tensor,
        y: Tensor,
        classes: int,
        seed: int,
        heads: int = 48,
        bins: int = 8,
        depth: int = 4,
        guided: bool = True,
        shuffle: bool = False,
    ) -> FrequencyMemory:
        """Fit to U only. Never supply a row whose label this memory will predict."""
        if (x.ndim != 2 or min(x.shape) < 1 or y.shape != (len(x),) or not 2 <= classes <= 10
                or heads < 1 or bins < 2 or depth < 1):
            raise ValueError("Invalid frequency table settings")
        depth = min(depth, x.size(1))
        if bins ** depth * heads * classes > 1 << 25:
            raise ValueError("Frequency table exceeds its entry budget")
        x, y = x.float(), y.long()
        gain = column_scale_gain(x, y, classes, seed)[0] if guided else x.new_zeros(x.size(1))
        axes, cuts = _paths(x, gain, heads, depth, bins, seed)
        if shuffle:
            gen = torch.Generator(device=x.device).manual_seed(seed + 755)
            y = y[torch.randperm(len(x), device=x.device, generator=gen)]
        prior = (torch.bincount(y, minlength=classes).float() + 1) / (len(x) + classes)
        counts = [x.new_zeros(heads, bins ** i * classes) for i in range(1, depth + 1)]
        tile = max(1, (1 << 23) // heads)
        for start in range(0, len(x), tile):
            stop = min(start + tile, len(x))
            for bank, code in zip(counts, _digits(x[start:stop], axes, cuts)):
                key = code * classes + y[None, start:stop]
                bank.scatter_add_(1, key, torch.ones_like(key, dtype=torch.float32))
        # Each class gets its share of four prior pseudo-observations.
        # Remove the intercept before using the features in a new table.
        log_prior = prior.log()
        evidence = [_center((t.view(heads, -1, classes) + 4 * prior).log() - log_prior) for t in counts]
        return cls(axes, cuts, evidence, prior, x.size(1))

    @torch.no_grad()
    def retrieve(self, x: Tensor) -> Tensor:
        """Mean log class evidence by prefix, with shape (rows, classes, order)."""
        if x.ndim != 2 or not len(x) or x.size(1) != self.features or x.device != self.axes.device:
            raise ValueError("Unexpected frequency lookup shape or device")
        heads, classes = self.axes.size(1), len(self.prior)
        tile = max(1, (1 << 23) // (heads * classes))
        index = torch.arange(heads, device=x.device)[:, None]
        out = []
        for part in x.float().split(tile):
            values = [bank[index, code].mean(0) for bank, code in zip(self.tables, _digits(part, self.axes, self.cuts))]
            out.append(torch.stack(values, -1))
        return torch.cat(out)


def input_group(data: Tensor, k: int, width: int) -> Tensor:
    """Place low, intermediate and high order evidence in the native group."""
    if not 1 <= k <= len(data) or data.ndim != 3 or min(*data.shape, width) < 1:
        raise ValueError("Invalid feature grouping")
    c = 1 if data.size(1) == 2 else data.size(1)
    indices = [round(j * (data.size(2) - 1) / (width - 1)) for j in range(width)] if width > 1 else [-1]
    features = data[:, -c:, indices]
    return GroupScale.fit(features, k).transform(features)
