"""Exact class counts for repeated rows in a disjoint bank.

A 64-bit key speeds the search. It never decides equality alone. We verify
each bank tie against the original features at build time and verify each
positive query against a representative. No label is part of a lookup key.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_calibration import _center


def _fingerprint(x: Tensor, coefficients: Tensor) -> Tensor:
    """Project canonical float32 bits with wraparound integer arithmetic."""
    if x.dtype != torch.float32 or x.ndim != 2 or x.size(1) != len(coefficients):
        raise ValueError("Expected a float32 table with the fitted feature count")
    # Signed zeros compare equal. All other finite float32 values have a
    # single bit representation. Group verification catches any collision.
    bits = torch.where(x == 0., 0., x).contiguous().view(torch.int32)
    return (bits * coefficients).sum(1)


@dataclass
class EqualRows:
    """An exact dictionary over preprocessed disjoint support rows."""

    x: Tensor
    coefficients: Tensor
    codes: Tensor
    order: Tensor
    prefix: Tensor
    repeated: float

    @classmethod
    @torch.no_grad()
    def build(cls, x: Tensor, y: Tensor, classes: int, seed: int, shuffle: bool = False) -> EqualRows:
        """Retain the row addresses and class prefix sums for one bank."""
        if (x.ndim != 2 or min(x.shape) < 1 or y.shape != (len(x),) or classes < 2
                or not torch.isfinite(x).all()):
            raise ValueError("Expected a finite nonempty bank with labels")
        gen = torch.Generator(device=x.device).manual_seed(seed + 967)
        for _ in range(4):
            coef = torch.randint(1, 2**62, (x.size(1),), device=x.device, generator=gen, dtype=torch.long) | 1
            codes, order = _fingerprint(x, coef).sort()
            tie = codes[1:] == codes[:-1]
            adjacent = x[order]
            unequal = (adjacent[1:] != adjacent[:-1]).any(1)
            if not (tie & unequal).any():
                break
        else:
            raise RuntimeError("Could not construct an unambiguous lookup key")
        share = (F.pad(tie, (0, 1)) | F.pad(tie, (1, 0))).float().mean()
        if shuffle:
            gen.manual_seed(seed + 677)
            y = y[torch.randperm(len(y), device=x.device, generator=gen)]
        prefix = F.pad(F.one_hot(y[order].long(), classes).cumsum(0, dtype=torch.float32), (0, 0, 1, 0))
        return cls(x, coef, codes, order, prefix, float(share))

    @torch.no_grad()
    def counts(self, query: Tensor) -> Tensor:
        """Count every equal support. An unseen value always receives a zero count."""
        key = _fingerprint(query, self.coefficients)
        first = torch.searchsorted(self.codes, key)
        stop = torch.searchsorted(self.codes, key, right=True)
        j = self.order[first.clamp_max(len(self.order) - 1)]
        same = (self.x[j] == query).all(1)
        return (self.prefix[stop] - self.prefix[first]) * same[:, None]

    def tensors(self) -> list[Tensor]:
        """List all device tensors, including original values for equality verification."""
        return [t for t in vars(self).values() if isinstance(t, Tensor)]


def equality_group(counts: Tensor, mode: str = "mass") -> Tensor:
    """Retrieve class proportions at several prior strengths, or only shared sample counts."""
    c = counts.size(1)
    confidence = counts.sum(1, keepdim=True).log1p().expand_as(counts)
    if mode == "density":
        return confidence[..., None].expand(-1, -1, 3)
    if mode not in ("mass", "label", "binary"):
        raise ValueError("Unknown agreement group")
    if mode == "binary":
        counts = counts.clamp_max(1.)
    low, high = (_center((counts + a / c).log()) for a in (1., 16.))
    last = confidence if mode == "mass" else _center((counts + 4. / c).log())
    return torch.stack((low, high, last), -1)
