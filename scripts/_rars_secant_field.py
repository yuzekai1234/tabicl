"""Finite-difference group coordinates for the same calibrated shallow signal.

    bash scripts/run_rars_functional.sh qsec secant first
    bash scripts/run_rars_unified.sh rsec01 4 4 1 study_rars_reg_functional.py --mode secant --tag rsec01

The reader and output weights are held fixed. Only the coordinates sent to
the existing joint inverse differ. No test or validation targets are inputs.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import pi, sqrt

import torch
from torch import Tensor

from _rars_rei_recipe import LAMBDA, REAL_LAMBDA, update
from _rars_unified import EvidenceField

KINDS = ("", "_mean", "_detail", "_equal")
CLASS_ARMS = ("old",) + tuple(s+t for s in ("log", "prob", "root") for t in KINDS)
REAL_ARMS = ("old", "point8") + tuple(s+t for s in ("linear", "weighted", "shared") for t in KINDS)


# ---- The sum across groups recovers the finite difference, not a first-order expansion
def simplex(logits: Tensor, parts: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Transform logit contributions to probability and square-root contributions."""
    if parts.ndim != 3 or parts.shape[:2] != logits.shape:
        raise ValueError("Expected logits and contributions by row and class")
    x = parts - parts.mean(1, keepdim=True)
    final = logits.log_softmax(1)
    base = (logits-x.sum(2)).log_softmax(1)
    gap = (final-base).abs()
    divided = torch.where(gap > 0., -torch.expm1(-gap)/gap.clamp_min(1.e-30), 1.)
    mass = torch.maximum(final, base).exp() * divided
    offset = (mass[..., None]*x).sum(1) / mass.sum(1, keepdim=True).clamp_min(1.e-30)
    change = (x - offset[:, None])*mass[..., None]
    pair = (.5*final).exp() + (.5*base).exp()
    root = 2.*change / pair[..., None].clamp_min(1.e-30)
    return x, change, root


def secant(z: Tensor, count: int = 8) -> Tensor:
    """Stable continuous extension of the spectral displacement divided by z."""
    grid = (torch.arange(count, device=z.device, dtype=z.dtype)+.5) / count
    frequency = sqrt(2.) * torch.special.erfinv(grid)
    half = z[:, None] * (.5*frequency)
    r = frequency * torch.sinc(half/pi) * (.5/sqrt(count))
    return torch.cat((torch.ones_like(z[:, None]), -half.sin()*r, half.cos()*r), dim=1)


def real_parts(
    z: Tensor, predictions: Tensor, weights: Tensor, order: Tensor,
) -> tuple[Tensor, Tensor]:
    """Give each source its own prediction or just its deviation from the common mean."""
    if (z.ndim != 1 or predictions.ndim != 2 or len(z) != len(predictions)
            or weights.shape != (3, predictions.size(1))):
        raise ValueError("Bad shape of the regression basis")
    raw = torch.empty_like(predictions)
    shared = torch.empty_like(predictions)
    for dst, w in zip((*order.tensor_split(2), slice(len(order), None)), weights, strict=True):
        mean = z[dst, None]
        raw[dst] = predictions[dst]*w
        shared[dst] = mean/predictions.size(1) + (predictions[dst]-mean)*w
    return raw, shared


# ---- Calibration is at the feature level. Reference energy never depends on the query batch.
def _norm(x: Tensor) -> Tensor:
    return (x-x.mean(0)).norm()


def match(data: Tensor, field: EvidenceField) -> Tensor:
    """Scale each fold and all queries with the support's centered norm ratio."""
    k = len(field.order)
    x = data.flatten(1).float()
    changed = torch.empty_like(x)
    for ref, dest in [(r, r) for r in field.order.tensor_split(2)] + [(slice(k), slice(k, None))]:
        level = _norm(field.scores[ref])
        ratio = level / _norm(x[ref]).clamp_min(1.e-7)
        changed[dest] = x[dest] * ratio.clamp_max(100.)
    return changed


def split(x: Tensor, field: EvidenceField) -> Iterator[tuple[str, Tensor]]:
    """Compare joint, common, group-specific, and equally energized channels."""
    mean = x.mean(-1, keepdim=True).expand_as(x)
    detail = x-mean
    yield "", match(x, field)
    m, d = match(mean, field), match(detail, field)
    yield "_mean", m
    yield "_detail", d
    yield "_equal", match(m+d, field)


def _apply(h: Tensor, orig: EvidenceField, scores: Tensor, lam: float) -> Tensor:
    if scores.size(1) >= h.size(1):
        raise ValueError("Require one balanced carrier per coordinate")
    field = EvidenceField(scores, orig.order, orig.confidence)
    return update(h, field, lam=lam)


def categorical(
    h: Tensor, field: EvidenceField, logits: Tensor, parts: Tensor,
) -> Iterator[tuple[str, Tensor]]:
    """Compare three decompositions of the same categorical readout."""
    yield "old", update(h, field)
    for name, data in zip(("log", "prob", "root"), simplex(logits, parts), strict=True):
        for suffix, scores in split(data, field):
            yield name + suffix, _apply(h, field, scores, LAMBDA)


def continuous(
    h: Tensor, field: EvidenceField, predictions: Tensor, weights: Tensor,
) -> Iterator[tuple[str, Tensor]]:
    """Use the same output reader and its exact cross-fitted source coefficients."""
    yield "old", update(h, field, lam=REAL_LAMBDA)
    z = field.scores[:, 0]
    raw, common = real_parts(z.double(), predictions.double(), weights.double(), field.order)
    step = secant(z)
    yield "point8", _apply(h, field, match(z[:, None]*step, field), REAL_LAMBDA)
    for name, x, slope in (("linear", raw, step[:, :1]), ("weighted", raw, step), ("shared", common, step)):
        data = x.float()[:, None, :] * slope[..., None]
        for suffix, scores in split(data, field):
            yield name + suffix, _apply(h, field, scores, REAL_LAMBDA)
