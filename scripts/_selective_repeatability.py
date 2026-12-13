"""Support-only split-half reliability of a proposed posterior write.

The two shallow views use disjoint U subsets with the same order of K.
This is a diagnostic shrinker. K votes and labels are still shared across
the two shallow fits. Treating them as independent estimates of the truth
would overstate the evidence. See study_selective_repeatability.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from _selective_signal import _strength
from tabicl._model._anchor_posterior import Pullback, RowMessage


# ---- Compare two centered measurements with their average
def _ratio(x: Tensor, y: Tensor, dim: int | None = None) -> Tensor:
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("Two aligned matrices are required")
    imputed = (x * y).sum(dim)
    total = ((x + y) * .5).square().sum(dim)
    return (imputed / total.clamp_min(1.e-9)).clamp(0., 1.)


def _residual(h: Tensor, z: Tensor, test: Tensor, scores: Tensor) -> Tensor:
    chart = Pullback.fit(h, z)
    return scores - chart.offset - (test.float() - chart.center) @ chart.read


@dataclass
class Repeatability:
    """A scalar per support fold, retained for independent query transforms."""

    marginal: Tensor
    residual: Tensor
    probability: Tensor
    signal: Tensor
    local: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls, h: Tensor, first: Tensor, second: Tensor, averaged: Tensor, k: int, order: Tensor,
    ) -> Repeatability:
        """Estimate the gate in K without access to any query distribution."""
        if (not 2 <= k <= len(h) or order.shape != (k,) or first.shape != second.shape
                or first.shape != averaged.shape or len(h) != len(averaged)):
            raise ValueError("Each fold must have two views of identical receivers")
        with torch.autocast(h.device.type, enabled=False):
            a, b, z = (t.float() - t.float().mean(1, keepdim=True) for t in (first, second, averaged))
            values = h.new_empty(5, len(h), dtype=torch.float32)
            rows = torch.arange(len(h), device=h.device)
            for ids in (*order.tensor_split(2), rows[:k]):
                targets = ids if len(ids) < k else rows[k:]
                if not len(targets):
                    continue
                left, right = a[ids], b[ids]
                u = _residual(h[ids], left, h[ids], left)
                v = _residual(h[ids], right, h[ids], right)
                mean = (u + v) * .5
                floor = mean.square().sum(1).mean()
                weight = _ratio(u, v)
                if len(ids) == k:
                    u = _residual(h[ids], left, h[targets], a[targets])
                    v = _residual(h[ids], right, h[targets], b[targets])
                # Shrink each local reliability estimate toward one virtual
                # observation at the support mean scale.
                cross = (u * v).sum(1) + floor * weight
                energy = ((u + v) * .5).square().sum(1) + floor
                local = (cross / energy.clamp_min(1.e-9)).clamp(0., 1.)
                p, q = left.softmax(-1), right.softmax(-1)
                values[0, targets] = _ratio(left - left.mean(0), right - right.mean(0))
                values[1, targets] = weight
                values[2, targets] = _ratio(p - p.mean(0), q - q.mean(0))
                values[3, targets] = weight * _strength(z[ids]).sqrt()
                values[4, targets] = local
        return cls(*values.unbind(0))

    def apply(self, d: Tensor, name: str) -> Tensor:
        """Preserve the natural norm bound on the original displacement."""
        if name not in ("marginal", "residual", "probability", "signal", "local"):
            raise ValueError("Unknown repeatability rule")
        return d * getattr(self, name)[None, :, None]


def _average(a: RowMessage, b: RowMessage) -> RowMessage:
    if a.active != b.active or a.gain != b.gain or not torch.equal(a.fold_order, b.fold_order):
        raise ValueError("Use the same active IDs, folds and projection strength")
    return RowMessage(.5 * (a.scores + b.scores), a.active, a.gain, fold_order=a.fold_order)
