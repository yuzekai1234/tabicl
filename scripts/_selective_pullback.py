"""Fit a dual ridge map on active rows, then apply it to a new batch.

A conditional label score learned on U is available for every query and
active row. Project it into the native latent coordinates using only the
active rows to infer the relationship. No calibration labels are used.
See study_selective_pullback.py for a paired experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


# ---- Linear chart fitted on active features only
@dataclass
class Pullback:
    """Label-space read projection and its regularized right inverse."""

    center: Tensor
    offset: Tensor
    read: Tensor
    write: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls, h: Tensor, scores: Tensor, ridge: float = 1., inverse: float = .1, metric: str = "identity",
    ) -> Pullback:
        """Use isotropic, variance-scaled or covariance-aware write directions."""
        if (h.ndim != 2 or scores.ndim != 2 or not len(h) or len(h) != len(scores)
                or min(ridge, inverse) <= 0 or metric not in ("identity", "covariance", "inverse", "diagonal")):
            raise ValueError("Invalid active data or ridge metric")
        with torch.autocast(h.device.type, enabled=False):
            center, offset = h.float().mean(0), scores.float().mean(0)
            x, y = h.float() - center, scores.float() - offset
            cov = x.T @ x
            scale = cov.diagonal().mean().clamp_min(1e-5)
            matrix = cov.clone()
            matrix.diagonal().add_(ridge * scale)
            read = torch.linalg.solve_ex(matrix, x.T @ y).result
            write = read
            if metric == "covariance":
                write = cov @ read / scale
            elif metric == "inverse":
                write = torch.linalg.solve_ex(matrix, read).result * scale
            elif metric == "diagonal":
                write = cov.diagonal()[:, None] * read / scale
            gram = read.T @ write
            gram.diagonal().add_(inverse * gram.diagonal().mean().clamp_min(1e-6))
            back = torch.linalg.solve_ex(gram, write.T).result
            return cls(center, offset, read, back)

    @torch.no_grad()
    def message(self, h: Tensor, scores: Tensor, mode: str = "residual") -> Tensor:
        """Map new score innovations into row space with a frozen reference."""
        if (h.ndim != 2 or scores.shape != (len(h), len(self.offset)) or h.size(1) != len(self.center)
                or mode not in ("residual", "lift", "erase")):
            raise ValueError("Invalid input coordinates")
        with torch.autocast(h.device.type, enabled=False):
            prediction = (h.float() - self.center) @ self.read
            observed = scores.float() - self.offset
            if mode == "lift":
                delta = observed
            elif mode == "erase":
                delta = -prediction
            else:
                delta = observed - prediction
            return delta @ self.write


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
