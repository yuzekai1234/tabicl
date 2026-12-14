"""Task-independent residual evidence directions on a fixed pre-ICL sequence.

Use through study_rars_joint_rei.py or study_rars_reg_rei.py. A task adapter
exposes row coordinates and a reference signal. A writer can access only the
receiver fold's hidden features and coordinates, never any query targets.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_frame_write import walsh
from _rars_value_write import _scale
from tabicl._model._anchor_posterior import Pullback


@dataclass
class Field:
    """Out-of-fold coordinates, reference signal and permutation on the receiving rows."""

    terms: Tensor
    signal: Tensor
    order: Tensor
    confidence: float = 1.

    def __post_init__(self) -> None:
        if self.terms.ndim != 2 or self.signal.ndim != 2 or self.order.ndim != 1:
            raise ValueError("Expected matrices of row signals and a support ordering")
        if len(self.signal) != len(self.terms) or not 4 <= len(self.order) < len(self.signal):
            raise ValueError("Incorrect query or support extent")


# ---- Task interfaces
def categorical(target: Tensor, p: Tensor, parts: Tensor, order: Tensor) -> Field:
    """Original class vocabulary, before any native digit encoding."""
    pi = F.one_hot(target, p.size(1)).float().mean(0)
    terms = (parts - parts.mean(1, keepdim=True)).flatten(1)
    return Field(terms, p - pi, order)


def continuous(
    z: Tensor, order: Tensor, gain: float, basis: Tensor | None = None, weights: Tensor | None = None,
) -> Field:
    """Native standardized scores, optionally keeping calibrated source contributions."""
    terms = z[:, None]
    if basis is not None:
        if weights is None or len(weights) != 3:
            raise ValueError("Need both fold weights and query weights")
        terms = torch.empty_like(basis, dtype=torch.float32)
        for rows, w in zip((*order.tensor_split(2), slice(len(order), None)), weights, strict=True):
            terms[rows] = (basis[rows] * w).float()
    return Field(terms, z[:, None], order, 2. * gain)


# ---- A common metric, fitted on training receivers only
def fixed(hidden: Tensor, field: Field, seed: int = 5119) -> Tensor:
    """Isometric projection of the score coordinates, with shared row-energy calibration."""
    h, order = hidden.float(), field.order
    frame = walsh(field.terms.size(1), h.size(1), h.device, seed)
    scale = h[:len(order)].norm() / len(order)**.5 / 8.
    return 2.**.5 * (scale * (_scale(field.terms, field.signal, order) @ frame)) * field.confidence


def _calibrate(x: Tensor, train: Tensor, reference: Tensor) -> Tensor:
    gain = (reference.norm() / train.norm().clamp_min(.001)).clamp_max(100.)
    return x * gain


def transport(hidden: Tensor, field: Field) -> dict[str, Tensor]:
    """Vary the projected innovation and carrier independently at matched training energy."""
    h, t, ref, order = hidden.float(), field.terms, field.signal, field.order
    k = len(order)
    result = {}
    basis = walsh(t.size(1), h.size(1), h.device, 5119)
    scale = 2.**.5 * h[:k].norm() / k**.5 / 8. * field.confidence
    for source, dest in [(g, g) for g in order.tensor_split(2)] + [(slice(k), slice(k, None))]:
        projection = Pullback.fit(h[source], t[source])
        obs = t - projection.offset
        pred = (h - projection.center) @ projection.read
        native = projection.write
        polar = F.normalize(projection.read.T, dim=1)
        for arm, signal, w in (
            ("center", obs, basis),
            ("novel", obs-pred, basis),
            ("partial", obs-.5*pred, basis),
            ("linear", obs, polar),
            ("new_linear", obs-pred, polar),
            ("native", obs, native),
            ("new_native", obs-pred, native),
            ("new_blend", obs-pred, polar + basis),
            ("partial_blend", obs-.5*pred, polar + basis),
        ):
            if arm not in result:
                result[arm] = torch.empty_like(h)
            mapped = signal @ w
            result[arm][dest] = scale * _calibrate(mapped[dest], mapped[source], ref[source])
    return result


def sweep(h: Tensor, field: Field) -> Iterator[tuple[str, Tensor]]:
    """Common first sweep. Each intervention changes only the message upstream of ICL."""
    d = fixed(h, field)
    yield "iso", d
    yield "reverse", -d
    yield "rotate", fixed(h, field, 317)
    yield "half", .5 * d
    yield "quarter", .25 * d
    yield "double", 2. * d
    yield from transport(h, field).items()
