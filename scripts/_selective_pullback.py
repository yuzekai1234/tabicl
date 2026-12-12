"""Fit a dual ridge map on active rows, then apply it to a new batch.

A conditional label score learned on U is available for every query and
active row. Project it into the native latent coordinates using only the
active rows to infer the relationship. No calibration labels are used.
See study_selective_pullback.py for a paired experiment.
"""

from __future__ import annotations

from torch import Tensor

from tabicl._model._anchor_posterior import Pullback

__all__ = ["Pullback", "coordinates"]


def coordinates(scores: Tensor, transform: str) -> Tensor:
    """Equivariant class scores with a prescribed amount of tail clipping."""
    if transform == "log":
        return scores
    if transform == "prob":
        return scores.softmax(1)
    if transform == "root":
        return scores.softmax(1).sqrt()
    if transform == "clip":
        return scores.clamp(-2., 2.)
    if transform == "smooth":
        return (scores.softmax(1) + .05 / scores.size(1)).log()
    raise ValueError("Unknown score coordinates")
