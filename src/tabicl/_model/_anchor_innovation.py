"""Decompose local full-support counts into a matched active estimate and its innovation.

The original missing-count signal compares unequal neighbor totals. Here we
also compare counts at equal rank, or at the same radius with a per-class
sampling rate. All evidence is evaluated relative to the deep probability
distribution with a small uniform floor. Only the equal-rank control requires
a second search on K. Neither the rank-matching nor the rate calculation
uses calibration labels during the probe read.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ._anchor_calibration import _center


# ---- Control variates over real neighbors
def counts(labels: Tensor, neighbors: Tensor, weights: Tensor, classes: int) -> list[Tensor]:
    """Accumulate multiscale weighted class counts without a row-by-neighbor-by-class array."""
    if neighbors.ndim != 2 or neighbors.size(1) < 1 or labels.shape != weights.shape:
        raise ValueError("Expected a neighbor index and one weight per support")
    table = weights.new_zeros(len(neighbors), classes, dtype=torch.float32)
    out = []
    pos = 0
    for scale in (1, 4, 16, 64):
        rows = neighbors[:, pos:scale]
        table.scatter_add_(1, labels[rows].long(), weights[rows].float())
        out.append(table.clone())
        pos = scale
    return out


@torch.no_grad()
def correction_terms(
    logits: Tensor,
    y: Tensor,
    ids: Tensor,
    population: Tensor,
    near: Tensor,
    selected: Tensor,
) -> dict[str, Tensor]:
    """Add finite differences at fixed probability mass, rank or query radius.

    All row identifiers index the full training table. For calibration, the
    population excludes the probe fold. The settled active set is identical
    between probe and prediction reads.
    """
    c = logits.size(1)
    if near.size(0) != len(logits) or selected.size(0) != len(logits) or not len(ids):
        raise ValueError("Mismatched query or active-set length")
    active = logits.new_zeros(len(y), dtype=torch.float32)
    active[ids] = 1.
    mass = torch.bincount(y[population].long(), minlength=c).float()
    chosen = torch.bincount(y[ids].long(), minlength=c).float()
    rate = (chosen + .5) / (mass + 1.)
    one = torch.ones_like(active)
    full = counts(y, near, one, c)
    observed = counts(y, near, active, c)
    nearest = counts(y, selected, one, c)
    base = logits.float().softmax(1) + .25 / c
    out = {}
    for s, whole, part, local in zip((1, 4, 16, 64), full, observed, nearest):
        r = (part.sum(1, keepdim=True) + 1.) / (whole.sum(1, keepdim=True) + 1.)
        out[f"match{s}"] = _center((whole + base).log() - (local + base).log())
        out[f"chance{s}"] = _center((whole * rate + base).log() - (part + base).log())
        out[f"mass{s}"] = _center((whole * r + base).log() - (part + base).log())
        out[f"active{s}"] = _center((local + 1. / c).log())
        out[f"error{s}"] = _center((whole - part - base / 1.25 * (whole - part).sum(1, keepdim=True))
                                    / (whole.sum(1, keepdim=True) + 1.).sqrt())
    return out
