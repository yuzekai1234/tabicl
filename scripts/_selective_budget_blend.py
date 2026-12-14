"""Spend some of the fixed K row states on honest calibration queries.

Use with study_selective_budget_blend.py. P is determined by size and RNG
before drawing A from the remaining candidates. Every P row is a query,
never a key. The forward pass contains exactly (K-P) + (P+Q) rows.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_policy import AnchorPlan


# ---- None of P's labels or rows may contribute to the primary prediction
def _split(
    x: Tensor, y: Tensor, classes: int, seed: int, total: int, divisor: int, limit: int,
) -> tuple[Tensor, Tensor]:
    """Choose A and P once, with P inside the charged row budget."""
    if divisor < 2 or limit < 1 or not 4 <= total <= (len(y) + 1) // 2:
        raise ValueError("Need 4 to ceil(N/2) deep rows and a strict calibration fraction")
    p = max(1, min(total // divisor, limit))
    plan = AnchorPlan.build(x, y, classes, total - p, seed, p, "sample", 2048)
    if len(plan.ids) + len(plan.probes) != total or len(plan.probes) != p:
        raise ValueError("Failed to split the nominal deep budget")
    return plan.ids, plan.probes


def _subset(n: int, ids: Tensor, probes: Tensor) -> tuple[Tensor, AnchorPlan]:
    """Re-index only A and U. Removing the reserved IDs must also preserve feature order."""
    if torch.cat((ids, probes)).unique().numel() != len(ids) + len(probes):
        raise ValueError("Keys and calibration rows must be distinct")
    keep = torch.ones(n, dtype=torch.bool, device=ids.device)
    keep[probes] = False
    rows = torch.where(keep)[0]
    selected = torch.searchsorted(rows, ids)
    if not torch.equal(rows[selected], ids):
        raise RuntimeError("Active row alignment changed")
    return rows, AnchorPlan(selected, ids[:0], None, "fixed", None)


# ---- Task-local arbitration. No term is normalized on a query batch.
def _design(deep: Tensor, shallow: Tensor, recipe: str) -> Tensor:
    diff = shallow - deep
    base = .75 * deep + .25 * shallow
    if recipe == "weight":
        return diff[..., None]
    if recipe == "temp":
        return base[..., None]
    if recipe == "both":
        return torch.stack((diff, base), -1)
    if recipe == "bias":
        c = deep.size(1)
        center = torch.eye(c, device=deep.device) - 1. / c
        return torch.cat((diff[..., None], base[..., None], center.expand(len(base), -1, -1)), 2)
    if recipe != "vary":
        raise ValueError("Unknown arbitration rule")
    p, q = deep.softmax(1), shallow.softmax(1)
    advantage = p.amax(1, keepdim=True) - q.amax(1, keepdim=True)
    distance = .5 * (p - q).abs().sum(1, keepdim=True)
    return torch.stack((diff, base, diff * advantage, diff * distance), -1)


@torch.no_grad()
def _fit(
    design: Tensor, base: Tensor, y: Tensor, penalty: float = 16., iterations: int = 5,
) -> Tensor:
    """Damped multinomial logistic Newton updates around the original 0.75/0.25 blend."""
    if (design.ndim != 3 or design.shape[:2] != base.shape or len(y) == 0 or y.shape != base.shape[:1]
            or penalty <= 0 or iterations < 1):
        raise ValueError("Expected matching probe-only predictions and labels")
    x = design.float()
    target = F.one_hot(y.long(), x.size(1)).float()
    w = x.new_zeros(x.size(2))
    ridge = penalty * torch.eye(len(w), device=x.device)
    fractions = x.new_tensor([1., .5, .25, .125, 0.])
    for _ in range(iterations):
        prob = (base + x @ w).softmax(1)
        grad = (x * (prob - target)[..., None]).sum((0, 1)) + penalty * w
        centered = x - (prob[..., None] * x).sum(1, keepdim=True)
        hess = centered.flatten(0, 1).T @ (centered * prob[..., None]).flatten(0, 1)
        step = torch.linalg.solve_ex(hess + ridge, grad).result
        options = w[:, None] - step[:, None] * fractions
        logp = (base[..., None] + x @ options).log_softmax(1)
        loss = -(logp * target[..., None]).sum((0, 1)) + .5 * penalty * options.square().sum(0)
        w = options.index_select(1, loss.argmin().reshape(1)).flatten()
    return w


@torch.no_grad()
def _mix(
    deep: Tensor, shallow: Tensor, labels: Tensor, recipe: str, penalty: float = 16.,
) -> tuple[Tensor, Tensor]:
    p = len(labels)
    if deep.shape != shallow.shape or not 0 < p < len(deep):
        raise ValueError("Need a matching calibration prefix and independent predictions")
    d, s = _center(deep.float()), _center(shallow.float())
    base = .75 * d + .25 * s
    # Compute the calibration design independently of query shape and values.
    features = _design(d[:p], s[:p], recipe)
    weights = _fit(features, base[:p], labels, penalty)
    if recipe == "weight":
        weights = weights.clamp(-.25, .75)
    result = base[p:] + _design(d[p:], s[p:], recipe) @ weights
    return result, weights
