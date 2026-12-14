"""Inject omitted-row evidence while preserving support first and second moments.

Use via study_selective_turn.py. Rotate the row axis of an encoder output
separately on each protected support half. The update for a new row uses
the map fitted on K only. The implicit rotation has rank at most 2C away
from identity. No square support or query interaction is formed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from _selective_signal import _strength


# ---- A commutator step for centered kernel alignment
RULES = ("tangent", "turn", "reverse", "strong", "posterior", "ridge", "oblique", "angular")


def _center(x: Tensor) -> tuple[Tensor, Tensor]:
    # Recenter once more after removing the first value so that a repeated
    # vector maps to exact zeros even when its mean had rounding error.
    x = x.float()
    offset = x[:1] + (x - x[:1]).mean(0)
    return offset, x - offset


def _target(z: Tensor, rule: str) -> Tensor:
    return z.float().softmax(-1) if rule == "posterior" else z.float()


@dataclass
class Rotation:
    """Extension of a Cayley transformation to one unobserved hidden state.

    Attributes
    ----------
    mean, offset : Tensor
        Hidden and posterior reference means.
    address : Tensor
        Hidden-to-score map, normalized by its total energy on the fit rows.
    evidence : Tensor
        Inverse scale of the centered evidence.
    directions : Tensor
        Two C-by-D updates constructed from the same support-only solve.
    rule : str
        Direction, strength or nonisometric control.
    """

    mean: Tensor
    offset: Tensor
    address: Tensor
    evidence: Tensor
    directions: Tensor
    rule: str

    @classmethod
    @torch.no_grad()
    def fit(cls, hidden: Tensor, scores: Tensor, rule: str = "turn") -> Rotation:
        """Return the row transform and its exact in-sample extension."""
        if (rule not in RULES or hidden.ndim != 2 or scores.ndim != 2 or len(hidden) != len(scores)
                or len(hidden) < 1 or scores.size(1) < 2 or not hidden.size(1)):
            raise ValueError("Invalid reference")
        with torch.autocast(hidden.device.type, enabled=False):
            mean, x = _center(hidden)
            offset, z = _center(_target(scores, rule))
            energy = _strength(scores).sqrt()
            c = z.size(1)
            # P = X (X^T Z). Only a D-by-C map and C columns per row.
            address = x.T @ z
            if rule == "ridge":
                cov = x.T @ x
                cov.diagonal().add_(cov.diagonal().mean().clamp_min(1.e-5))
                address = torch.linalg.solve_ex(cov, address).result
            p = x @ address
            evidence = z.square().sum().clamp_min(1.e-16).rsqrt()
            norm = p.square().sum().clamp_min(1.e-16).rsqrt()
            a, b = z * evidence, p * norm
            left = torch.cat((a, -b), dim=1)
            right = torch.cat((b, a), dim=1)
            gain = energy * (1. if rule == "strong" else -.5 if rule == "reverse" else .5)
            if rule == "angular":
                # Normalize the two-dimensional angle, especially for nearby
                # subspaces. The clamp still limits the global step.
                ab = a.T @ b
                sine = ((a.T @ a) * (b.T @ b) - ab * ab.T).sum().clamp_min(1.e-4).sqrt()
                gain = gain / sine.clamp_min(.25)
            weights = right.T @ x
            if rule == "oblique":
                # A rank-C additive update without the compensating negative arm.
                weights[c:] = 0.
            if rule not in ("tangent", "oblique"):
                system = torch.eye(2 * c, device=x.device) - (.5 * gain) * (right.T @ left)
                weights = torch.linalg.solve_ex(system, weights).result
            return cls(mean, offset, address * norm, evidence, gain * weights, rule)

    @torch.no_grad()
    def apply(self, hidden: Tensor, scores: Tensor) -> Tensor:
        """Compute displacements on any batch, with no query-dependent statistics."""
        if (hidden.ndim != 2 or hidden.size(1) != self.mean.size(1)
                or scores.shape != (len(hidden), self.offset.size(1))):
            raise ValueError("Wrong input width")
        with torch.autocast(hidden.device.type, enabled=False):
            z = (_target(scores, self.rule) - self.offset) * self.evidence
            b = (hidden.float() - self.mean) @ self.address
            return torch.cat((z, -b), dim=1) @ self.directions


def _turn(hidden: Tensor, z: Tensor, order: Tensor, rule: str, meter) -> Tensor:
    """Fit each protected half independently, then fit one out-of-sample map."""
    k = len(order)
    if (hidden.ndim != 3 or hidden.shape[:2] != (1, len(z)) or not 2 <= k < len(z)
            or order.ndim != 1):
        raise ValueError("Invalid joint input")
    h = hidden[0]
    out = torch.empty_like(h, dtype=torch.float32)
    with meter.phase("write"):
        for hold in order.tensor_split(2):
            x, scores = h[hold], z[hold]
            out[hold] = Rotation.fit(x, scores, rule).apply(x, scores)
        proj = Rotation.fit(h[:k], z[:k], rule)
        meter.data["write"]["scalar"] += h[:k].numel()
    with meter.phase("project"):
        out[k:] = proj.apply(h[k:], z[k:])
        meter.data["project"]["scalar"] += h[k:].numel()
    return out[None]
