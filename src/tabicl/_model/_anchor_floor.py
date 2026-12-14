"""Minimal edits to a guided active set for very infrequent labels."""

from __future__ import annotations

import torch
from torch import Tensor

from ._anchor_memory import _complement


@torch.no_grad()
def class_floor(
    labels: Tensor, ids: Tensor, probes: Tensor, classes: int, seed: int, minimum: int,
) -> Tensor:
    """Reserve up to a floor in each visible class while preserving all other chosen IDs.

    No calibration labels, test features or accuracy estimates are used. Remove
    a uniform subset of eligible original anchors, protecting the floor in
    each donor class. The total number of deep support rows stays fixed.
    """
    if (not len(ids) or ids.ndim != 1 or probes.ndim != 1 or labels.ndim != 1
            or torch.cat((ids, probes)).unique().numel() != len(ids) + len(probes)
            or minimum < 0 or classes < 2):
        raise ValueError("Require distinct supports and probes, and a nonnegative minimum")
    if minimum == 0:
        return ids
    device = ids.device
    gen = torch.Generator(device=device).manual_seed(seed + 809)
    y = labels.long()
    free = _complement(torch.cat((ids, probes))[None], len(y))[0]
    before = torch.bincount(y[ids], minlength=classes)
    target = (before + torch.bincount(y[free], minlength=classes)).clamp_max(min(minimum, len(ids) // classes))
    need = (target - before).clamp_min(0)
    if not need.any():
        return ids

    def ranks(rows: Tensor) -> Tensor:
        # Seeded uniform order in each class without materializing class masks.
        perm = torch.randperm(len(rows), device=device, generator=gen)
        order = perm[y[rows[perm]].argsort(stable=True)]
        counts = torch.bincount(y[rows], minlength=classes)
        start = (counts.cumsum(0) - counts)[y[rows[order]]]
        pos = torch.empty_like(order)
        pos[order] = torch.arange(len(order), device=device) - start
        return pos

    insert = free[ranks(free) < need[y[free]]]
    can_remove = torch.nonzero(ranks(ids) >= target[y[ids]]).flatten()
    if len(insert) > len(can_remove):
        raise RuntimeError("Class floor exceeds the available donor count")
    drop = can_remove[torch.randperm(len(can_remove), device=device, generator=gen)[:len(insert)]]
    selected = ids.clone()
    selected[drop] = insert
    return selected.sort().values
