"""Fit a per-table linear map from active shallow values to deep states.

The difference of two normalized reads cancels an affine intercept. Therefore
we only need to fit and cache a small matrix per head per layer. This avoids
creating any N-row deep state tensor for the inactive part of the memory.
"""

from __future__ import annotations

import torch
from torch import Tensor


def align_values(values: Tensor, deep: Tensor, regularization: float = 0.1) -> Tensor:
    """Fit a differentiable, variance-scaled ridge map on actual active rows.

    Parameters
    ----------
    values : Tensor of shape (batch, heads, K, width)
        Shallow memory values at the selected indices, before retrieval.
    deep : Tensor of shape (batch, heads, K, rank)
        Projected hidden states of the same active rows and in the same order.
    regularization : float
        Positive ridge coefficient in standardized coordinates.

    Returns
    -------
    Tensor of shape (batch, heads, width, rank)
        A per-head matrix for transforming a difference of shallow reads.
        No query feature or target enters the fit.
    """
    if (values.ndim != 4 or deep.ndim != 4 or values.shape[:3] != deep.shape[:3]
            or not values.size(2) or regularization <= 0):
        raise ValueError("Invalid value alignment inputs")
    with torch.autocast(device_type=values.device.type, enabled=False):
        x, y = values.float(), deep.float()
        x = x - x.mean(2, keepdim=True)
        y = y - y.mean(2, keepdim=True)
        scale = (x.square().mean(2, keepdim=True) + 1e-4).rsqrt()
        x = x * scale
        transpose = x.transpose(-1, -2) / x.size(2)
        gram = transpose @ x
        eye = torch.eye(x.size(-1), device=x.device, dtype=x.dtype)
        # I times positive regularization makes the system positive definite,
        # including the K=1 and constant-value cases.
        chol, _ = torch.linalg.cholesky_ex(gram + regularization * eye)
        return torch.cholesky_solve(transpose @ y, chol) * scale.transpose(-1, -2)
