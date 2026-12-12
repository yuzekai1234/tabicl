"""Choose real anchors by matching class-conditional counts at learned addresses.

The same visible tree partition used for retrieval supplies T coordinates
per row. Same-class proposals are disjoint. A batch of swaps is accepted
only if its joint discrepancy decreases after all collisions are counted.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from tabicl._model._anchor_boost import ResidualTables
from tabicl._model._anchor_leaf import _leaf_indices


# ---- Within-class systematic sampling
def systematic(y: Tensor, selected: Tensor, statistic: Tensor, seed: int, c: int) -> Tensor:
    """Preserve quotas exactly and give each ordered interval its proportional count."""
    if y.shape != statistic.shape or y.ndim != 1 or not 0 < len(selected) < len(y):
        raise ValueError("Require one ordering key per row and a strict selection")
    gen = torch.Generator(device=y.device).manual_seed(seed + 192)
    perm = torch.randperm(len(y), generator=gen, device=y.device)
    ordered = perm[statistic[perm].argsort(stable=True)]
    ids = ordered[y[ordered].argsort(stable=True)]
    classes = y[ids].long()
    count = torch.bincount(classes, minlength=c)
    quota = torch.bincount(y[selected].long(), minlength=c)
    origin = (count.cumsum(0) - count)[classes]
    rank = torch.arange(len(y), device=y.device) - origin
    offset = (torch.rand(c, generator=gen, device=y.device, dtype=torch.float64) * count).long()
    p = rank * quota[classes] + offset[classes]
    take = ((p + quota[classes]) // count[classes]) > (p // count[classes])
    return ids[take].sort().values


def addresses(model: ResidualTables, x: Tensor, count: int) -> Tensor:
    """Evaluate uniformly spaced trees without building an N by K table."""
    if not 1 <= count <= len(model.tables):
        raise ValueError("Invalid address count")
    trees = torch.arange(count, device=x.device) * len(model.tables) // count
    sub = replace(model, columns=model.columns[trees], thresholds=model.thresholds[trees], tables=model.tables[trees])
    return torch.stack(list(_leaf_indices(sub, x)), 1)


# ---- Discrepancy in real-row sufficient statistics
def _bins(data: Tensor, cells: int) -> Tensor:
    out = torch.zeros(cells, device=data.device)
    return out.scatter_add_(0, data.reshape(-1), torch.ones(data.numel(), device=data.device))


@torch.no_grad()
def exchange(
    y: Tensor,
    selected: Tensor,
    code: Tensor,
    leaves: int,
    classes: int,
    seed: int,
    rounds: int,
    fraction: float = .25,
) -> tuple[Tensor, Tensor]:
    """Explore fixed-quota swaps and return the active IDs and accepted error trajectory."""
    if (code.ndim != 2 or len(code) != len(y) or not 0 < len(selected) < len(y) or rounds < 0
            or not 0 < fraction <= 1 or classes < 2 or leaves < 2):
        raise ValueError("Invalid exchange data or budgets")
    y = y.long()
    device, k = y.device, len(selected)
    t = code.size(1)
    gen = torch.Generator(device=device).manual_seed(seed + 7517)
    index = code.long() + leaves * (torch.arange(t, device=device) + t * y[:, None])
    cells = t * leaves * classes
    sizes = torch.bincount(y, minlength=classes)
    quota = torch.bincount(y[selected], minlength=classes)
    hist = _bins(index, cells).view(classes, -1)
    target = (hist * (quota / sizes.clamp_min(1))[:, None]).flatten()
    weight = 1. / (target + 1.)
    diff = _bins(index[selected], cells) - target
    error = (diff.square() * weight).sum()
    history = [error]
    take = torch.zeros_like(y, dtype=torch.bool)
    take[selected] = True
    active, inactive = selected.clone(), torch.where(~take)[0]
    active = active[y[active].argsort()]
    inactive = inactive[y[inactive].argsort()]
    count = torch.minimum(quota, sizes - quota)
    rank = torch.arange(k, device=device) - (quota.cumsum(0) - quota)[y[active]]
    pos = torch.where(rank < count[y[active]])[0]
    reserve = sizes - quota
    other = (reserve.cumsum(0) - reserve)[y[active[pos]]] + rank[pos]

    def scramble(ids: Tensor) -> Tensor:
        # Integer keys avoid class-boundary rounding. The high bits encode the label.
        noise = torch.randint(1 << 32, ids.shape, generator=gen, device=device)
        return ids[((y[ids] << 32) | noise).argsort()]

    for _ in range(rounds):
        active, inactive = scramble(active), scramble(inactive)
        old, new = active[pos], inactive[other]
        i, j = index[old], index[new]
        change = (1. - 2. * diff[i]) * weight[i] + (1. + 2. * diff[j]) * weight[j]
        delta = (change * (i != j)).sum(1)
        proposed = (delta < 0.) & (torch.rand(len(pos), generator=gen, device=device) < fraction)
        update = torch.where(proposed, new, old)
        candidate = active.clone()
        candidate[pos] = update
        gap = _bins(index[candidate], cells) - target
        value = (gap.square() * weight).sum()
        accept = value < error
        swap = proposed & accept
        active[pos] = torch.where(swap, new, old)
        inactive[other] = torch.where(swap, old, new)
        diff = torch.where(accept, gap, diff)
        error = torch.minimum(error, value)
        history.append(error)
    return active.sort().values, torch.stack(history)
