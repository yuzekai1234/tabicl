"""Reallocate a bounded fraction of each context to infrequent support labels.

This is a controlled test of class coverage at a fixed number of deep states.
No query label is used. The optional adjustment is relative to the original
context on the same geometry, not a claim of exact label-shift correction.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ._partition import Partition
from ._regions import _draw


# ---- Reserve capped global support for scarce labels
@dataclass
class RareAllocation:
    """Context assignment and a class-frequency correction in log-probability units."""

    plan: Partition
    adjustment: Tensor


@torch.no_grad()
def reserve_rare(
    plan: Partition,
    copies: int,
    threshold: float = 0.05,
    limit: float = 0.25,
) -> RareAllocation:
    """Add rare supports in place of a subset of common local examples.

    Parameters
    ----------
    plan : Partition
        Balanced owner map and a baseline with a fixed number of slots.
    copies : int
        Target maximum number of complete rare-class copies across contexts.
        With one, preserve local rare rows even when the table is thinned.
    threshold : float, default=0.05
        Proportion below which a support class is eligible.
    limit : float, default=0.25
        Cap on the fraction of slots that can be reserved explicitly. Never
        use this cap to evict a baseline rare support from its context.
    """
    layout = plan.layout
    y = layout.index.labels.long()
    classes = layout.index.classes
    g, k = plan.ids.shape
    if (not 0 < threshold <= 1 or not 0 < limit < 1 or not 1 <= copies <= g
            or g != layout.groups or g != layout.views):
        raise ValueError("Invalid reserve or context count")
    count = torch.bincount(y, minlength=classes)
    rare = count[y] < threshold * len(y)
    total = int(rare.sum())
    zero = torch.zeros((g, classes), dtype=torch.float32, device=y.device)
    if not total:
        return RareAllocation(plan, zero)
    ids = torch.arange(len(y), device=y.device)
    result, shifts = [], []
    # A half count avoids instability when a rare class is entirely absent
    # in an original region. The classifier retains the full vocabulary.
    for region, base in enumerate(plan.ids):
        local = layout.owner == region
        held = base[rare[base]]
        # Keep baseline rare rows, then fill local ones, then borrow
        # out-of-region rows up to the shared prevalence target.
        local_count = int((local & rare).sum())
        desired = max(local_count, (copies * total + g - 1) // g if copies > 1 else 0)
        keep = max(len(held), min(int(limit * k), desired, total))
        if keep <= len(held):
            result.append(base)
            shifts.append(zero[region])
            continue
        unused = rare.clone()
        unused[held] = False
        rest = ids[unused & local]
        add = _draw(rest, y, min(len(rest), keep - len(held)), layout.seed + region + 40, 0)
        space = keep - len(held) - len(add)
        foreign = ids[unused & ~local]
        extra = _draw(foreign, y, space, layout.seed + region + 80, 0)
        normal = base[~rare[base]]
        common = _draw(normal, y, k - keep, layout.seed + region + 120, 0)
        selected = torch.cat((held, add, extra, common)).sort().values
        before = torch.bincount(y[base], minlength=classes)
        after = torch.bincount(y[selected], minlength=classes)
        result.append(selected)
        shifts.append((before + 0.5).log() - (after + 0.5).log())
    return RareAllocation(Partition(layout, torch.stack(result)), torch.stack(shifts))
