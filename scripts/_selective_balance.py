"""Balance a real K-row sample across the full visible class distribution.

Used by study_selective_balance.py. Every alternative has precisely the
same K, reserved set and per-class quota. Two approaches are investigated:
a random-start systematic sample in an ordered list, or a few parallel
passes of disjoint pair swaps that decrease the within-class mean error.
No use of evaluation queries, dense similarity matrix, or synthetic tokens.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_policy import AnchorPlan

# ---- Class quotas are shared with the one-bank baseline
RULES = ("sample", "random", "axis", "morton", "sketch", "ridge", "linear", "moment", "hybrid")


@torch.no_grad()
def systematic(y: Tensor, quota: Tensor, score: Tensor, gen: torch.Generator) -> Tensor:
    """Choose exactly q out of m at a random lattice phase in each class."""
    if score.shape != y.shape or y.ndim != 1 or not len(y) or quota.ndim != 1:
        raise ValueError("Expected a score and class for each real support")
    m = torch.bincount(y, minlength=len(quota))
    if m.shape != quota.shape or (quota < 0).any() or (quota > m).any():
        raise ValueError("Quota incompatible with available rows")
    draw = torch.randperm(len(y), generator=gen, device=y.device)
    draw = draw[score[draw].argsort(stable=True)]
    order = draw[y[draw].argsort(stable=True)]
    labels = y[order]
    rank = torch.arange(len(y), device=y.device) - (m.cumsum(0) - m)[labels]
    phase = (torch.rand(len(m), device=y.device, dtype=torch.float64, generator=gen) * m).long()
    start = rank * quota[labels] + phase[labels]
    return order[(start % m[labels]) + quota[labels] >= m[labels]].sort().values


@torch.no_grad()
def _morton(x: Tensor) -> Tensor:
    """Interleave seven bits of up to eight bounded coordinates."""
    if x.ndim != 2 or not 1 <= x.size(1) <= 8:
        raise ValueError("Expected up to eight coordinates")
    bins = ((x.atan() / math.pi + .5) * 128).floor().long().clamp_(0, 127)
    axes = torch.arange(x.size(1), device=x.device)
    code = torch.zeros(len(x), dtype=torch.long, device=x.device)
    for b in range(7):
        code |= (((bins >> b) & 1) << (8 * b + 7 - axes)).sum(1)
    return code


@torch.no_grad()
def _scores(x: Tensor, y: Tensor, c: int, gen: torch.Generator, rule: str) -> Tensor:
    if rule == "random":
        return x.new_zeros(len(x))
    if rule == "sketch":
        proj = torch.randn(x.size(1), 8, device=x.device, generator=gen)
        return _morton((x @ proj) / math.sqrt(x.size(1)))
    target = F.one_hot(y, c).float()
    cross = x.T @ (target - target.mean(0))
    if rule == "ridge":
        gram = x.T @ x
        gram.diagonal().add_(gram.diagonal().mean().clamp_min(1e-5))
        w = torch.linalg.solve_ex(gram, cross).result
        return (x @ w).gather(1, y[:, None]).flatten()
    quality = (cross.square() / target.sum(0).clamp_min(1)).sum(1)
    cols = quality.argsort(descending=True, stable=True)[:8]
    return x[:, cols[0]] if rule == "axis" else _morton(x[:, cols])


# ---- Each pass chooses a best prefix of disjoint, same-class exchanges
def _pair_ids(y: Tensor, rows: Tensor, cap: Tensor, gen: torch.Generator) -> Tensor:
    order = rows[torch.randperm(len(rows), generator=gen, device=y.device)]
    order = order[y[order].argsort(stable=True)]
    labels = y[order]
    mass = torch.bincount(labels, minlength=len(cap))
    rank = torch.arange(len(rows), device=y.device) - (mass.cumsum(0) - mass)[labels]
    return order[rank < cap[labels]]


def _sum(x: Tensor, y: Tensor, c: int) -> Tensor:
    return x.new_zeros((c, x.size(1))).index_add_(0, y, x)


@torch.no_grad()
def refine(
    x: Tensor, y: Tensor, ids: Tensor, classes: int, gen: torch.Generator, steps: int = 4,
) -> Tensor:
    """Minimize linear feature discrepancy, allowing no swap at any step."""
    if x.ndim != 2 or y.shape != (len(x),) or steps < 0 or ids.ndim != 1 or not len(ids):
        raise ValueError("Expected a nonempty real support subset")
    n, c = len(x), classes
    count = torch.bincount(y, minlength=c)
    kept = torch.bincount(y[ids], minlength=c)
    cap = torch.minimum(kept, count - kept)
    if not cap.any() or steps == 0:
        return ids
    target = _sum(x, y, c) * (kept / count.clamp_min(1))[:, None]
    start = cap.cumsum(0) - cap
    for _ in range(steps):
        left = _pair_ids(y, ids, cap, gen)
        right = _pair_ids(y, _complement(ids[None], n)[0], cap, gen)
        gap = _sum(x[ids], y[ids], c) - target
        delta = x[right] - x[left]
        score = (delta * gap[y[left]]).sum(1) / delta.norm(dim=1).clamp_min(1e-6)
        order = score.argsort(stable=True)
        order = order[y[left[order]].argsort(stable=True)]
        labels = y[left[order]]
        prefix = F.pad(delta[order].cumsum(0), (0, 0, 1, 0))
        proposed = gap[labels] + prefix[1:] - prefix[start[labels]]
        loss = proposed.square().sum(1)
        best = gap.square().sum(1).scatter_reduce_(0, labels, loss, reduce="amin")
        # A strict decrease, with ties taken at the shortest improving prefix.
        pos = torch.arange(len(labels), device=y.device)
        improve = (loss == best[labels]) & (loss < gap.square().sum(1)[labels])
        end = pos.new_full((c,), len(pos)).scatter_reduce_(
            0, labels, torch.where(improve, pos, len(pos)), reduce="amin",
        )
        chosen = order[(end[labels] < len(pos)) & (pos <= end[labels])]
        active = torch.zeros(n, device=y.device, dtype=torch.bool)
        active[ids] = True
        active[left[chosen]] = False
        active[right[chosen]] = True
        ids = active.nonzero().flatten()
    return ids


@torch.no_grad()
def choose(
    x: Tensor, y: Tensor, c: int, k: int, seed: int, limit: int, selection: str,
) -> tuple[Tensor, Tensor]:
    """Keep the same class counts and reserve as the production stratified sample."""
    if selection not in RULES:
        raise ValueError("Unknown balancing rule")
    original = AnchorPlan.build(x, y, c, k, seed, limit, "sample", 2048)
    if selection == "sample":
        return original.ids, original.probes[:0]
    visible = _complement(original.probes[None], len(y))[0]
    local = torch.searchsorted(visible, original.ids)
    labels = y[visible].long()
    z = x[visible].float()
    z = ((z - z.mean(0)) / z.std(0, correction=0).clamp_min(1e-6)).clamp(-4., 4.)
    gen = torch.Generator(device=x.device).manual_seed(seed + 7713)
    if selection not in ("linear", "moment"):
        quota = torch.bincount(labels[local], minlength=c)
        local = systematic(labels, quota, _scores(z, labels, c, gen, selection), gen)
    if selection in ("moment", "hybrid", "linear"):
        features = z
        if selection != "linear":
            proj = torch.randn(z.size(1), 64, device=z.device, generator=gen) / math.sqrt(z.size(1))
            phase = z @ proj
            features = torch.cat((z, z.square() * .5, phase.sin(), phase.cos()), dim=1)
        local = refine(features, labels, local, c, gen)
    return visible[local], original.probes[:0]
