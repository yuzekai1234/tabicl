"""Residualize overlapping label counts before presenting them to the K rows.

Used by study_selective_cells.py. Each omitted row has at most 21 addresses.
A dual ridge solve alternates grouped sums and gathers; there is no explicit
row kernel, U by K similarity array, or enumerated Cartesian product.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from _selective_key_memory import KeyMemory, _encode, _position


# ---- All groups are represented by the first matching sorted address.
PENALTY = 4.
STEPS = 10


def _rank(keys: KeyMemory, x: Tensor) -> Tensor:
    code = _position(keys.values, x.T.index_select(0, keys.columns))
    return _position(keys.keys, _encode(code, keys.pairs, keys.values.size(1)))


def _permute(ids: Tensor, y: Tensor, seed: int) -> Tensor:
    """Break co-occurrence while keeping every cell's complete label histogram."""
    g, n = ids.shape
    if y.shape != (n,):
        raise ValueError("One class per row required")
    gen = torch.Generator(device=y.device).manual_seed(seed + 447)
    order = torch.argsort(y, stable=True)
    # Independent random orders within each class and each address field.
    noise = torch.rand((g, n), generator=gen, device=y.device)
    source = torch.argsort(y.float()[None] * 2. + noise, dim=1, stable=True)
    result = torch.empty_like(ids)
    result[:, order] = ids.gather(1, source)
    return result


def _pool(values: Tensor, ids: Tensor, damp: Tensor) -> Tensor:
    g, n = ids.shape
    c = values.size(1)
    totals = values.new_zeros(g, n, c)
    totals.scatter_add_(1, ids[..., None].expand(-1, -1, c), values[None].expand(g, -1, -1))
    return totals.mul_(damp)


def _operator(values: Tensor, ids: Tensor, damp: Tensor) -> Tensor:
    """Apply I plus the sum of the regularized group-mean operators."""
    coeff = _pool(values, ids, damp)
    return values + coeff.gather(1, ids[..., None].expand_as(coeff)).sum(0)


def _solve(
    target: Tensor,
    ids: Tensor,
    damp: Tensor,
    steps: int = STEPS,
) -> tuple[Tensor, Tensor]:
    """Conjugate gradients in parallel for all classes, including absent ones."""
    if (target.ndim != 2 or ids.ndim != 2 or ids.size(1) != len(target)
            or damp.shape != (*ids.shape, 1) or steps < 1 or not ids.numel()):
        raise ValueError("Expected one damping parameter per address")
    x = torch.zeros_like(target)
    r = p = target
    energy = start = r.square().sum(0)
    eps = torch.finfo(r.dtype).tiny
    for _ in range(steps):
        ap = _operator(p, ids, damp)
        a = torch.where(energy > 1.e-14 * start, energy / (p * ap).sum(0).clamp_min(eps), 0.)
        x = x + a * p
        r = r - a * ap
        now = r.square().sum(0)
        p = r + (now / energy.clamp_min(eps)) * p
        energy = now
    check = _operator(x, ids, damp) - target
    relative = (check.square().sum(0) / start.clamp_min(eps)).sqrt()
    return _pool(x, ids, damp), relative


# ---- Fit the new channels on U before using the FoldReadout calibration on K.
@dataclass
class CellMemory:
    """Add two residual channels for single cells and pairs to the count dictionary."""

    keys: KeyMemory
    weights: Tensor
    relative: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls, keys: KeyMemory, x: Tensor, y: Tensor, mode: str, seed: int,
    ) -> CellMemory:
        """Solve with true or class-permuted incidences, or keep uncoupled group sums."""
        if mode not in ("joint", "broken", "independent") or len(x) != keys.keys.size(1) or y.shape != (len(x),):
            raise ValueError("Unknown comparison or incompatible omitted rows")
        ids = _rank(keys, x)
        if mode == "broken":
            ids = _permute(ids, y, seed)
        target = F.one_hot(y.long(), len(keys.prior)).float() - keys.prior
        mass = keys.counts.sum(2, keepdim=True)
        if mode == "independent":
            weights = _pool(target, ids, (2. * mass + PENALTY).reciprocal())
            return cls(keys, weights, target.new_zeros(1))
        weights, relative = _solve(target, ids, (mass + PENALTY).reciprocal())
        return cls(keys, weights, relative)

    @property
    def width(self) -> int:
        """Count all additional calibration channels."""
        return self.keys.width + 2

    @property
    def prior(self) -> Tensor:
        """Use only the smoothed U label distribution."""
        return self.keys.prior

    def read(self, target: Tensor) -> Tensor:
        """Return exact counts and signed class contrasts with no query batch statistics."""
        terms = self.keys.read(target)
        g, n, c = self.weights.shape
        first = len(self.keys.columns)
        out = terms.new_empty(len(target), c, 2)
        for rows, dest in zip(target.split(32768), out.split(32768)):
            ids = _rank(self.keys, rows)
            index = ids.clamp_max(n - 1)[..., None].expand(g, -1, c)
            w = self.weights.gather(1, index) * (ids < n)[..., None]
            total = torch.stack((w[:first].sum(0), w[first:].sum(0)), dim=2)
            z = torch.asinh(total / self.prior[None, :, None])
            dest.copy_(z - z.mean(1, keepdim=True))
        return torch.cat((terms, out), 2)

    def tensors(self) -> list[Tensor]:
        """Return fitted persistent tensors, including report statistics."""
        return self.keys.tensors() + [self.weights, self.relative]
