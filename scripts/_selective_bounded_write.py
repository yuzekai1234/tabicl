"""Damp an ill-conditioned score write with a displacement budget per row.

Use with study_selective_bounded_write.py. In each direction with singular
value t the operator norm factor t / (t^2 + rho) is at most 1 / (2 sqrt(rho)).
Adding ||r||^2 / E to rho therefore limits the *unscaled* update to half
the reference RMS radius sqrt(E), including out-of-sample queries. Large
requests in unreachable directions decay instead of reaching saturation.
"""

from __future__ import annotations

import torch
from torch import Tensor

from _selective_signal import _strength
from tabicl._model._anchor_posterior import Pullback, RowMessage


# ---- Only a C-by-C eigendecomposition per reference fold
MODES = ("radial", "budget", "robust", "tight", "steep")


def _solve(read: Tensor, r: Tensor, energy: Tensor, coef: float = 1.) -> Tensor:
    if (read.ndim != 2 or r.ndim != 2 or r.size(1) != read.size(1)
            or energy.numel() != 1 or coef <= 0.):
        raise ValueError("Require aligned innovations and one positive budget coefficient")
    # Small matrices in f64 avoid tiny spurious modes of centered scores.
    gram = read.double().T @ read.double()
    values, basis = torch.linalg.eigh(gram)
    ridge = .1 * gram.diagonal().mean().clamp_min(1.e-6)
    local = coef * r.double().square().sum(1, keepdim=True) / energy.double().clamp_min(1.e-24)
    normal = values.clamp_min(0.) + ridge + local
    inverse = ((r.double() @ basis) / normal) @ (basis.T @ read.double().T)
    return torch.where(energy > 0., inverse.float(), 0.)


def _part(h: Tensor, z: Tensor, new: Tensor, scores: Tensor, mode: str) -> Tensor:
    if mode not in MODES:
        raise ValueError("Unknown norm control")
    with torch.autocast(h.device.type, enabled=False):
        fit = Pullback.fit(h, z)
        energy = (h.float() - fit.center).square().sum(1).mean()
        residual = scores.float() - fit.offset - (new.float() - fit.center) @ fit.read
        g = _strength(z)
        if mode == "radial":
            raw = residual @ fit.write
            allowed = .5 * energy.sqrt()
            return raw * (allowed / raw.norm(dim=1, keepdim=True).clamp_min(1.e-15)).clamp_max(1.) * g.sqrt()
        update = _solve(fit.read, residual, energy, coef=4. if mode == "tight" else 1.)
        if mode == "budget":
            return update
        return update * (g if mode == "steep" else g.sqrt())


@torch.no_grad()
def _write(hidden: Tensor, message: RowMessage, mode: str) -> Tensor:
    """The queries share the regularized readout but each has its own damping."""
    k, order = message.active, message.fold_order
    if (hidden.ndim != 3 or hidden.shape[:2] != (1, len(message.scores)) or not 2 <= k <= len(message.scores)
            or order is None or order.shape != (k,)):
        raise ValueError("Need one sequence and two disjoint calibration folds")
    h, z = hidden[0], message.scores
    out = torch.empty_like(h, dtype=torch.float32)
    for group in order.tensor_split(2):
        out[group] = _part(h[group], z[group], h[group], z[group], mode)
    if k < len(h):
        out[k:] = _part(h[:k], z[:k], h[k:], z[k:], mode)
    return message.gain * out[None]
