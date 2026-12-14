"""Design a probability-preserving support subset and its exact complement.

Use via study_selective_pivotal.py. Within each class we keep the number
of eligible and selected rows fixed. Related rows compete via local pivotal
sampling (Grafström et al., Biometrics 2012), here in parallel on rank orders.
"""

from __future__ import annotations

import torch
from torch import Tensor

import _selective_curve as curve
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._axis_regions import column_scale_gain
from tabicl._model._rank_memory import _rank


# ---- Only the joint law changes. Each unit keeps its marginal probability.
POLICIES = ("sample", "random", "spaced", "local", "rotate", "distant")


def _contest(a: Tensor, b: Tensor, size: Tensor, draw: Tensor) -> tuple[Tensor, Tensor]:
    up = (size - a).minimum(b)
    down = a.minimum(size - b)
    step = torch.where(draw * (up + down) < down, up, -down)
    return a + step, b - step


def _arrange(scores: Tensor, labels: Tensor, c: int) -> tuple[Tensor, Tensor, Tensor]:
    # Stable sorting twice is lexicographic and avoids packing a rank code
    # and its class in a signed 64-bit integer.
    first = torch.argsort(scores, stable=True)
    order = first[torch.argsort(labels[first], stable=True)]
    counts = torch.bincount(labels, minlength=c)
    offsets = (counts.cumsum(0) - counts)[labels[order]]
    rank = torch.arange(len(order), device=labels.device) - offsets
    return order, rank, counts


def _systematic(code: Tensor, y: Tensor, quota: Tensor, gen: torch.Generator) -> Tensor:
    order, rank, sizes = _arrange(code, y, len(quota))
    # Uniform random starting point on the integer grid within each class.
    # Every contiguous interval in this particular order has discrepancy < 1.
    jitter = torch.rand(len(sizes), device=y.device, generator=gen, dtype=torch.float64)
    offset = (sizes * jitter).long()
    label = y[order]
    inc = quota[label]
    point = rank * inc + offset[label]
    take = (point + inc) // sizes[label] > point // sizes[label]
    return order[take]


def _pivotal(code: Tensor, y: Tensor, quota: Tensor, gen: torch.Generator, mode: str) -> Tensor:
    size = torch.bincount(y, minlength=len(quota))[y]
    # Integer mass is probability times the size of the row's own stratum.
    mass = quota[y]
    free = ((mass > 0) & (mass < size)).nonzero().flatten()
    for step in range(len(y).bit_length() + 1):
        if not len(free):
            break
        direction = step % len(code) if mode == "rotate" else 0
        order, rank, count = _arrange(code[direction, free], y[free], len(quota))
        ids = free[order]
        if mode == "distant":
            use = rank < count[y[ids]] // 2
            left = ids[use]
            right = ids[use.nonzero().flatten() + (count[y[left]] + 1) // 2]
        else:
            use = (rank % 2 == 0) & (rank + 1 < count[y[ids]])
            pos = use.nonzero().flatten()
            left, right = ids[pos], ids[pos + 1]
        u = torch.rand(len(left), device=y.device, generator=gen, dtype=torch.float64)
        mass[left], mass[right] = _contest(mass[left], mass[right], size[left], u)
        free = free[(mass[free] > 0) & (mass[free] < size[free])]
    if len(free):
        raise ValueError("Nonintegral remainder after pivotal rounding")
    return (mass == size).nonzero().flatten()


def _move(
    x: Tensor, y: Tensor, c: int, plan: AnchorPlan, seed: int, mode: str,
) -> Tensor:
    eligible = torch.ones(len(y), dtype=torch.bool, device=y.device)
    eligible[plan.probes] = False
    rows = eligible.nonzero().flatten()
    labels = y[rows].long()
    pattern = y[plan.ids].long()
    quota = torch.bincount(pattern, minlength=c)
    if (quota > torch.bincount(labels, minlength=c)).any():
        raise ValueError("Class quota exceeds eligible rows")
    gen = torch.Generator(device=y.device).manual_seed(seed + 16531)
    shuffled = torch.randperm(len(rows), generator=gen, device=x.device)
    rows, labels = rows[shuffled], labels[shuffled]
    if mode == "random":
        code = torch.arange(len(rows), device=x.device)[None]
    else:
        features = x[rows].float()
        level, detail = column_scale_gain(features, labels, c, seed)
        local = torch.argsort(detail, descending=True, stable=True)[:3]
        axes = curve._axes(torch.cat((level, detail)), local)
        rank = _rank(features.T.contiguous().sort().values, features)
        code = curve._morton(rank, axes)
    if mode == "spaced":
        chosen = _systematic(code[0], labels, quota, gen)
    else:
        chosen = _pivotal(code, labels, quota, gen, mode)
    # Keep even the order of labels the same. Randomize rows within class.
    chosen = chosen[torch.randperm(len(chosen), device=x.device, generator=gen)]
    label = labels[chosen]
    if not torch.equal(torch.bincount(label, minlength=c), quota):
        raise ValueError("Wrong class totals")
    selection = torch.empty_like(plan.ids)
    selection[torch.argsort(pattern, stable=True)] = rows[chosen[torch.argsort(label, stable=True)]]
    return selection


@torch.no_grad()
def _choose(
    x: Tensor, y: Tensor, c: int, k: int, seed: int, limit: int, selection: str,
) -> tuple[Tensor, Tensor]:
    if selection not in POLICIES or not 1 <= k < len(y) or y.shape != (len(x),):
        raise ValueError("Invalid local selection request")
    plan = AnchorPlan.build(x, y, c, k, seed, limit, "sample", 2048)
    ids = plan.ids if selection == "sample" else _move(x, y, c, plan, seed, selection)
    return ids, ids[:0]


def _imbalance(x: Tensor, y: Tensor, c: int, ids: Tensor, held: Tensor) -> float:
    """Class-conditional mean squared feature error relative to eligible rows."""
    available = torch.ones(len(y), dtype=torch.bool, device=y.device)
    available[held] = False
    features = x.float()
    std, mean = torch.std_mean(features[available], dim=0, correction=0)
    z = ((features - mean) / std.clamp_min(1.e-5)).clamp(-6, 6)

    def average(mask: Tensor) -> tuple[Tensor, Tensor]:
        target = y[mask].long()
        count = torch.bincount(target, minlength=c).float()
        total = features.new_zeros(c, z.size(1)).index_add_(0, target, z[mask])
        return total / count[:, None].clamp_min(1.), count

    a, _ = average(available)
    b, k = average(ids)
    return float(((a - b).square().mean(1) * k).sum() / len(k))
