"""Study coordinates for a bounded, support-conditioned hidden-state update.

Consumed by study_selective_coordinates.py on A800. The class posterior
used for prediction remains unchanged in every variant.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from tabicl._model._anchor_posterior import RowMessage


# ---- Location and scale always come from K
RULES = (
    "base", "prob", "root", "soft", "logroot", "tanh", "normal", "uniform", "robust", "limit", "smooth",
)


def _cdf(scores: Tensor, k: int) -> Tensor:
    """Half a pseudocount on each side gives a finite normal score for novel extremes."""
    rows = scores.T.contiguous()
    keys = rows[:, :k].sort(dim=1).values
    left = torch.searchsorted(keys, rows)
    right = torch.searchsorted(keys, rows, right=True)
    return ((left + right + 1) / (2. * (k + 1))).T.contiguous()


def _center(z: Tensor) -> Tensor:
    return z - z.mean(1, keepdim=True)


@torch.no_grad()
def writes(h: Tensor, scores: Tensor, k: int) -> Iterator[tuple[str, Tensor]]:
    """Apply identical pullbacks to logits, simplex coordinates, or empirical quantiles."""
    if h.ndim != 3 or h.shape[:2] != (1, len(scores)) or scores.ndim != 2 or not 1 < k <= len(scores):
        raise ValueError("Expected a complete active prefix and one hidden state per score")
    base = RowMessage(scores, k, .5)(h)
    yield "base", base
    z = _center(scores.float())
    ranks = _cdf(z, k)
    delta = z - z[:k].mean(0)
    scale = delta[:k].square().mean().clamp_min(1.e-6).sqrt()
    terms = (
        ("prob", z.softmax(1)),
        ("root", (.5 * z.log_softmax(1)).exp()),
        ("soft", (.5 * z).softmax(1)),
        ("logroot", delta.sign() * torch.log1p(delta.abs() / scale)),
        ("tanh", (delta / (2 * scale)).tanh()),
        ("normal", torch.erfinv((2 * ranks - 1).clamp(-.999999, .999999))),
        ("uniform", ranks),
    )
    for name, signal in terms:
        yield name, RowMessage(_center(signal), k, .5)(h)
    # Change only the length of the write, preserving the original direction.
    norms = base[0].norm(dim=1, keepdim=True)
    rms = norms[:k].square().mean().sqrt().clamp_min(1.e-6)
    yield "robust", base * (2 * rms / norms.clamp_min(1.e-6)).clamp_max(1.)
    centered = h[0].float() - h[0, :k].float().mean(0)
    ratio = norms / centered.norm(dim=1, keepdim=True).clamp_min(1.e-6)
    yield "limit", base * (.125 / ratio.clamp_min(1.e-6)).clamp_max(1.)
    yield "smooth", base * torch.rsqrt(1. + (ratio / .125).square())
