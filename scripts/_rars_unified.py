"""Common residual evidence injection for frozen TabICLv2.

Given receiver-wise cross-fitted evidence, split its innovation into a
correction through the existing linear readout and a new set of coordinates.
The two components solve a single minimum-norm problem. There are no trained
parameters, extra support tokens, attention hooks or extra decoder calls.

Use via study_rars_joint_rei.py or study_rars_reg_rei.py on A800.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_frame_write import walsh


@dataclass(frozen=True)
class EvidenceField:
    """Task adapter output. Support rows precede queries in their exact native order."""

    scores: Tensor
    order: Tensor
    confidence: float = 1.

    def __post_init__(self) -> None:
        if (self.scores.ndim != 2 or self.order.ndim != 1 or self.order.dtype != torch.long
                or self.scores.device != self.order.device or not 2 <= len(self.order) < len(self.scores)
                or self.scores.size(1) < 1 or not 0. <= self.confidence <= 1.):
            raise ValueError("Invalid evidence layout or confidence")


# ---- The only two target adapters
def class_field(parts: Tensor, p: Tensor, labels: Tensor, order: Tensor) -> EvidenceField:
    """Center each readout term over the original classes. Match the posterior shift energy."""
    if parts.shape[:2] != p.shape or len(labels) != len(order) or parts.ndim != 3:
        raise ValueError("Inconsistent probability, term or support shape")
    pi = F.one_hot(labels, p.size(1)).float().mean(0)
    t = (parts - parts.mean(1, keepdim=True)).flatten(1)
    z = torch.empty_like(t, dtype=torch.float32)
    k = len(order)
    for source, dest in [(g, g) for g in order.tensor_split(2)] + [(slice(k), slice(k, None))]:
        factor = ((p[source] - pi).norm() / t[source].norm().clamp_min(.001)).clamp_max(100.)
        z[dest] = t[dest] * factor
    return EvidenceField(z, order)


def scalar_field(standardized: Tensor, order: Tensor, confidence: float) -> EvidenceField:
    """The native regression scale already defines a dimensionless scalar field."""
    if standardized.ndim != 1:
        raise ValueError("Expected one prediction per real row")
    return EvidenceField(standardized.float()[:, None], order, confidence)


# ---- No task, label or query distribution access below this point
def _ridge(x: Tensor, y: Tensor, regularization: float = 1.) -> Tensor:
    d = x.size(1)
    # Dual when the support is short. Scale the same ridge by trace / width in either case.
    dual = len(x) < d
    gram = x @ x.T if dual else x.T @ x
    ridge = (gram.diagonal().sum() / d).clamp_min(1.e-7) * regularization
    gram.diagonal().add_(ridge)
    coef = torch.linalg.solve_ex(gram, y if dual else x.T @ y).result
    return x.T @ coef if dual else coef


def _inverse(a: Tensor, frame: Tensor, lam: float, native: bool = True, new: bool = True) -> Tensor:
    gram = a.T @ a
    gram.diagonal().add_(lam)
    rhs = (a.T if native else 0.) + (sqrt(lam) * frame if new else 0.)
    return torch.linalg.solve_ex(gram, rhs).result


def correction(a: Tensor, residual: Tensor, lam: float) -> tuple[Tensor, Tensor]:
    """Minimum-norm solution U, V to UA + sqrt(lam) V = residual before folding."""
    if lam <= 0.:
        raise ValueError("The augmented channel must have nonzero weight")
    gram = a.T @ a
    gram.diagonal().add_(lam)
    z = torch.linalg.solve_ex(gram, residual.T).result.T
    return z @ a.T, sqrt(lam) * z


@torch.no_grad()
def inject(
    hidden: Tensor,
    field: EvidenceField,
    *,
    lam: float = 4.,
    gain: float = .5,
    seed: int = 5119,
    ablate: str = "none",
    ridge: float = 1.,
) -> Tensor:
    """Return a row displacement in native units, without modifying the sequence.

    Parameters
    ----------
    hidden : Tensor
        Frozen row representations before adding support labels, (K+Q, d).
    field : EvidenceField
        Cross-fitted scores in the order of these same rows.
    lam : float
        Squared scale of the auxiliary coordinates.
    gain : float
        Step size in the augmented inverse.
    seed : int
        Fixed balanced Walsh frame seed.
    ablate : str
        Controlled removals. Removing one term keeps the whole joint denominator.
    ridge : float
        Scatter-scaled penalty for reading an existing coordinate from the native state.
    """
    if (hidden.ndim != 2 or len(hidden) != len(field.scores) or hidden.device != field.scores.device
            or lam <= 0. or ridge <= 0. or ablate not in {"none", "native", "new", "residual", "both", "negate"}):
        raise ValueError("Invalid injection inputs")
    with torch.autocast(hidden.device.type, enabled=False):
        h, t, order = hidden.float(), field.scores.float(), field.order
        k = len(order)
        radius = h[:k].norm().clamp_min(1.e-6) / sqrt(k)
        x = h / radius
        w = walsh(t.size(1), h.size(1), h.device, seed)
        if ablate == "negate":
            w = -w
        delta = torch.empty_like(h)
        for ref, dest in [(f, f) for f in order.tensor_split(2)] + [(slice(k), slice(k, None))]:
            center, offset = x[ref].mean(0), t[ref].mean(0)
            a = _ridge(x[ref] - center, t[ref] - offset, ridge)
            r = t[dest] - offset
            if ablate not in ("residual", "both"):
                r = r - (x[dest] - center) @ a
            if ablate == "both":
                delta[dest] = (r @ w) / sqrt(lam)
            else:
                b = _inverse(a, w, lam, native=ablate != "native", new=ablate != "new")
                delta[dest] = r @ b
        return delta * (gain * field.confidence * radius)
