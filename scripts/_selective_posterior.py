"""Alternative feature-group and row projection ablations on the omitted bank.

The held-out rows inside U never reach neural computation. The outer probe
fold P, active IDs K and production queries Q are absent from the fit. This
separates a task-local shallow predictor from any training of TabICL itself.
Used by study_selective_posterior.py.
"""

from __future__ import annotations

import torch
from torch import Tensor

from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_groups import GroupScale
from tabicl._model._anchor_posterior import OmittedPrior

__all__ = ["OmittedPrior", "encode_prior", "align_prior"]


# ---- Encode the prior as ordinary input features or a row displacement
def encode_prior(logits: Tensor, k: int, width: int, mode: str) -> Tensor:
    """Normalize only on active rows, with one group per class contrast."""
    if logits.ndim != 2 or not 0 < k < len(logits) or width < 1:
        raise ValueError("Invalid prior or support size")
    score = _center(logits)
    prob = score.softmax(1)
    c = 1 if logits.size(1) == 2 else logits.size(1)
    if mode == "mixed":
        values = (score, prob, (prob * (1 - prob)).sqrt(), prob.clamp_min(1e-6).log())
    elif mode == "score":
        values = (score,)
    elif mode == "prob":
        values = (prob,)
    else:
        raise ValueError("Unknown prior representation")
    data = torch.stack([values[j % len(values)][:, -c:] for j in range(width)], -1)
    return GroupScale.fit(data, k).transform(data)


def align_prior(h: Tensor, scores: Tensor, k: int, ridge: float = 1.) -> Tensor:
    """Fit a linear posterior decoder on K then write back its unexplained component.

    Use the least-squares direction in corresponding row coordinates. Only the
    offset is returned. The native label projection and labels remain unchanged.
    """
    if h.ndim != 2 or scores.ndim != 2 or not 0 < k < len(h) or len(h) != len(scores) or ridge <= 0:
        raise ValueError("Expected matched hidden states and class logits")
    with torch.autocast(h.device.type, enabled=False):
        x = h.float() - h[:k].float().mean(0)
        y = scores.float() - scores[:k].float().mean(0)
        cov = x[:k].T @ x[:k]
        cov.diagonal().add_(ridge * cov.diagonal().mean().clamp_min(1e-5))
        w = torch.linalg.solve_ex(cov, x[:k].T @ y[:k]).result
        gram = w.T @ w
        gram.diagonal().add_(.1 * gram.diagonal().mean().clamp_min(1e-6))
        reverse = torch.linalg.solve_ex(gram, w.T).result
        return (y - x @ w) @ reverse
