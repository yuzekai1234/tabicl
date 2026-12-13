"""Posterior-induced row kernels, without a row-by-row kernel matrix.

Use with study_selective_bipartite.py. The class posterior on a reference
fold defines a reversible two-step walk from real rows to classes and back.
Only the centered C-dimensional coordinates and their moments are needed.
The labels used for calibration are external to that fold.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from tabicl._model._anchor_posterior import RowMessage


# ---- Small matrix powers and ridge residuals
VARIANTS = ("walk", "root", "polar", "diffuse")


def _invroot(gram: Tensor) -> Tensor:
    value, basis = torch.linalg.eigh((gram + gram.T).double() / 2.)
    # The centered coordinates are singular by construction. Suppress modes
    # at floating-point noise level; do not reroute mass into the null space.
    valid = value > (value.max().clamp_min(1.e-10) * 1.e-7)
    scale = torch.where(valid, value.clamp_min(1.e-20).rsqrt(), 0.)
    return ((basis * scale) @ basis.T).to(gram.dtype)


@dataclass
class Walk:
    """A frozen extension of a centered posterior walk on one support set.

    Attributes
    ----------
    center, mean : Tensor
        Reference means of the row states and posterior probabilities.
    read : Tensor
        Ridge predictor of standardized posterior contrasts from row states.
    write : Tensor
        A C by D transport into the original row coordinates.
    """

    center: Tensor
    mean: Tensor
    read: Tensor
    write: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, hidden: Tensor, logits: Tensor, method: str) -> Walk:
        """Fit on K or one of its calibration folds, never on queries."""
        if (hidden.ndim != 2 or logits.ndim != 2 or not len(hidden) or len(hidden) != len(logits)
                or logits.size(1) < 2 or hidden.size(1) < 1 or method not in VARIANTS):
            raise ValueError("Invalid reference rows, scores or walk")
        with torch.autocast(hidden.device.type, enabled=False):
            h = hidden.float()
            prob = logits.float().softmax(1)
            n, c = prob.shape
            center = h.mean(0)
            mean = prob.double().mean(0).float()
            x = h - center
            z = (prob - mean) * mean.clamp_min(1.e-8).rsqrt()
            cross = z.T @ x / n
            # Both 'walk' and 'diffuse' use the centered transition kernel.
            # 'root' uses its PSD square root. 'polar' fits the closest
            # partial isometry, with an RMS bound set by the feature energy.
            write = cross
            if method == "root":
                write = _invroot(z.T @ z / n) @ cross
            if method == "polar":
                energy = x.square().sum() / (n * (c - 1))
                write = energy.sqrt() * (_invroot(cross @ cross.T) @ cross)
            if method == "diffuse":
                read = cross.T.new_zeros(cross.T.shape)
            else:
                cov = x.T @ x / n
                ridge = cov.diagonal().mean().clamp_min(1.e-8)
                cov.diagonal().add_(ridge)
                read = torch.linalg.solve_ex(cov, cross.T).result
            # Protect constant columns or whole rows when centering in FP32.
            noise = (8. * torch.finfo(h.dtype).eps) ** 2 * center.square().mean()
            write = torch.where(x.square().mean() <= noise, 0., write)
            return cls(center, mean, read, write)

    @torch.no_grad()
    def apply(self, hidden: Tensor, logits: Tensor) -> Tensor:
        """Return independent displacements using a fixed reference chart."""
        if (hidden.ndim != 2 or hidden.size(1) != len(self.center) or logits.shape != (len(hidden), len(self.mean))):
            raise ValueError("Invalid target dimensions")
        with torch.autocast(hidden.device.type, enabled=False):
            z = (logits.float().softmax(1) - self.mean) * self.mean.clamp_min(1.e-8).rsqrt()
            return (z - (hidden.float() - self.center) @ self.read) @ self.write


# ---- The same active masks as the calibrated score readout
@torch.no_grad()
def _write(hidden: Tensor, msg: RowMessage, method: str) -> Tensor:
    x, k, z = hidden[0], msg.active, msg.scores
    if (hidden.ndim != 3 or len(hidden) != 1 or len(z) != len(x) or msg.fold_order is None
            or not 2 <= k <= len(x) or msg.fold_order.shape != (k,)):
        raise ValueError("Need active prefix, cross-fitted posterior and a single context")
    result = torch.empty_like(x, dtype=torch.float32)
    for ids in msg.fold_order.tensor_split(2):
        h, s = x[ids], z[ids]
        result[ids] = Walk.fit(h, s, method).apply(h, s)
    if k < len(x):
        result[k:] = Walk.fit(x[:k], z[:k], method).apply(x[k:], z[k:])
    return result[None] * msg.gain
