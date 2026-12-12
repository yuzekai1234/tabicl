"""Isolate the value of omitted rows along a learned sequence of spatial addresses.

Fix the histogram bins and split tests from the visible labels. Replay
the entire logit trajectory using just the active observations to update
the leaves. This is an intervention on sufficient statistics at the same
locations, not an independent K-only tree learner.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_boost import ResidualTables, _aggregate, _digits
from ._anchor_calibration import _center


# ---- Replay a fixed partition
def _leaf_indices(bank: ResidualTables, x: Tensor, cells: int = 1 << 22) -> Iterator[Tensor]:
    """Evaluate blocks of addresses on one population to bound transient storage."""
    z = _digits(x.float(), bank.cuts)
    trees, leaves, _ = bank.tables.shape
    rows = torch.arange(len(x), device=x.device)[None]
    width = max(1, cells // len(x))
    for block in torch.arange(trees, device=x.device).split(width):
        address = z.new_zeros(len(block), len(x))
        for level in range(leaves.bit_length() - 1):
            loc = address + (1 << level) - 1
            axis = bank.columns[block[:, None], loc]
            threshold = bank.thresholds[block[:, None], loc]
            address = address * 2 + (z[rows, axis] > threshold)
        yield from address.unbind(0)


@torch.no_grad()
def replay(
    bank: ResidualTables,
    x: Tensor,
    y: Tensor,
    ridge: float,
    rate: float,
    stable: bool = False,
) -> ResidualTables:
    """Refit intercept and class updates with the same regularizer as the source."""
    _, leaves, classes = bank.tables.shape
    if (x.ndim != 2 or x.size(1) != len(bank.cuts) or len(x) < 1 or y.shape != (len(x),)
            or ridge <= 0 or not 0 < rate <= 1):
        raise ValueError("Expected labeled supports and valid Newton settings")
    tables = torch.zeros_like(bank.tables)
    y = y.long()
    bias = _center((torch.bincount(y, minlength=classes).float() + 1.).log())
    target = F.one_hot(y, classes).float()
    scores = bias.expand(len(x), -1).clone()
    for i, group in enumerate(_leaf_indices(bank, x)):
        prob = scores.softmax(1)
        residual = torch.cat((target - prob, prob * (1. - prob)), 1)
        grad, hess = _aggregate(residual, group, leaves, stable).chunk(2, dim=1)
        update = _center((grad / (hess + ridge)).clamp(-4., 4.)) * (rate * (classes - 1) / classes)
        scores.add_(update[group])
        tables[i] = update
    return replace(bank, bias=bias, tables=tables)


def signals(name: str, logits: Tensor) -> dict[str, Tensor]:
    """Expose a series of evidence levels to the shared class readout."""
    if not name or logits.ndim != 3:
        raise ValueError("Expected a named sequence of logits")
    return {name + str(i): t for i, t in enumerate(logits.unbind(-1))}
