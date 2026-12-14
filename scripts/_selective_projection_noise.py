"""Regularize a posterior write using the noise scale of its fitted ridge directions.

Use with study_selective_projection_noise.py. For a centered design X the
linear smoother is S = X (X'X + lambda I)^-1 X'. Apply the residual degrees
of freedom formula on the centered subspace, with the intercept already
removed (Buja, Hastie and Tibshirani 1989, Linear Smoothers and Additive
Models). The row residuals here are dependent and contain ridge bias. The
scale is a heuristic for shrinkage, not an unbiased variance estimate.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from tabicl._model._anchor_posterior import Pullback, RowMessage


RULES = ("paired", "off", "quarter", "extra", "light", "unit", "strong", "heavy", "scalar", "positive", "guard")
STRENGTH = {"light": .25, "unit": 1., "strong": 4., "heavy": 16.}


# ---- All solves have feature or class dimension. Do not form a K by K smoother.
@dataclass
class _Noise:
    projection: Pullback
    covariance: Tensor
    residual_df: Tensor
    direction_mass: Tensor
    risk: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, h: Tensor, scores: Tensor) -> _Noise:
        """Get a separate noise matrix for each active fold or all K query coordinates."""
        if len(h) < 2:
            raise ValueError("At least two active rows per fold")
        with torch.autocast(h.device.type, enabled=False):
            projection = Pullback.fit(h, scores)
            x = h.float() - projection.center
            r = scores.float() - projection.offset - x @ projection.read
            gram = x.T @ x
            ridge = gram.diagonal().mean().clamp_min(1e-5)
            eye = torch.eye(x.size(1), device=x.device)
            inv = torch.linalg.solve_ex(gram + ridge * eye, eye).result
            scale = inv @ gram
            # tr(S) and tr(S^2) follow by the cyclic trace identity.
            df = len(h) - 1. - 2 * scale.trace() + (scale * scale.T).sum()
            # Under i.i.d. row noise with class covariance Sigma the
            # contribution to E[W'W] equals tr(A A') Sigma, A = inv X'.
            mass = (scale * inv).sum().clamp_min(0.)
            covariance = (r.T @ r) * (mass / df.clamp_min(1.))
            risk = covariance.trace() / projection.read.square().sum().clamp_min(1e-10)
            return cls(projection, covariance, df, mass, risk)

    @torch.no_grad()
    def chart(self, rule: str) -> Pullback:
        """Use class-dependent regularization or a scalar control."""
        base = self.projection
        if rule in STRENGTH:
            gram = base.read.T @ base.read
            gram.diagonal().add_(.1 * gram.diagonal().mean().clamp_min(1e-6))
            matrix = gram + STRENGTH[rule] * self.covariance
            write = torch.linalg.solve_ex(matrix, base.read.T).result
            return replace(base, write=write)
        if rule == "scalar":
            return replace(base, write=base.write / (1. + self.risk))
        if rule == "positive":
            return replace(base, write=base.write * (1. - self.risk).clamp_min(0.))
        if rule == "guard":
            return replace(base, write=base.write * (1. - 4. * self.risk).clamp_min(0.))
        raise ValueError("Unknown projection regularizer")


# ---- Fit each K-side projection on scores from its own half only.
@torch.no_grad()
def _writes(
    observed: Tensor, message: RowMessage, diagnostics: dict,
) -> Iterator[tuple[str, Tensor | None]]:
    k = message.active
    if (observed.ndim != 3 or observed.shape[:2] != (1, len(message.scores))
            or not 4 <= k < observed.size(1) or message.fold_order is None):
        raise ValueError("Need one joint sequence and two populated folds")
    h, z = observed[0], message.scores
    base = message(observed)
    yield "paired", base
    yield "off", None
    yield "quarter", .5 * base
    yield "extra", 1.5 * base
    first, second = message.fold_order.tensor_split(2)
    fit = [first, second, slice(0, k)]
    target = [first, second, slice(k, None)]
    charts = [_Noise.fit(h[group], z[group]) for group in fit]
    diagnostics.update(
        df=[float(c.residual_df) for c in charts], risk=[float(c.risk) for c in charts],
        mass=[float(c.direction_mass) for c in charts],
    )
    for rule in RULES[4:]:
        update = torch.empty_like(base[0])
        for chart, group in zip(charts, target):
            update[group] = chart.chart(rule).message(h[group], z[group])
        yield rule, message.gain * update[None]
