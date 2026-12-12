"""Support-only active sets with class coverage and geometry from all rows."""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ._pages import _bisect
from ._selective import stratified_indices


def _balanced_cells(keys: Tensor, y: Tensor, sample: Tensor, seed: int) -> Tensor:
    """Keep the exact stratified quotas and draw one representative per equal-mass cell."""
    n, k = len(keys), len(sample)
    order = _bisect(keys, math.ceil(math.log2(k)), seed)
    # Preserve the local support order inside each class.
    order = order[y[order].argsort(stable=True)]
    counts = torch.bincount(y)
    quota = torch.bincount(y[sample], minlength=len(counts))
    classes = y[sample].sort().values
    first = (counts.cumsum(0) - counts)[classes]
    local = torch.arange(k, device=y.device) - (quota.cumsum(0) - quota)[classes]
    lo = local * counts[classes] // quota[classes]
    hi = (local + 1) * counts[classes] // quota[classes]
    gen = torch.Generator(device=y.device).manual_seed(seed)
    noise = torch.rand(k, generator=gen, device=y.device)
    pos = first + lo + (noise * (hi - lo)).long().minimum(hi - lo - 1)
    return order[pos].sort().values


def _disputed(keys: Tensor, y: Tensor, k: int, seed: int, criterion: str) -> Tensor:
    """Augment a stratified seed with rows poorly covered or locally in conflict."""
    a = max(k // 2, min(k, len(y.unique())))
    core = stratified_indices(y, a, seed)
    if a == k:
        return core
    center = keys[core].T
    scores = []
    for offset in range(0, len(y), max(1, 2**22 // a)):
        rows = keys[offset:offset + max(1, 2**22 // a)]
        sim = rows @ center
        if criterion == "coverage":
            scores.append((1 - sim.amax(-1)).clamp_min(0))
        else:
            top = sim.topk(min(16, a))
            matching = y[core[top.indices]] == y[offset:offset + len(rows), None]
            confidence = (matching.float() * (top.values * 20).softmax(-1)).sum(-1)
            scores.append(1 - confidence)
    weights = torch.cat(scores).clamp_min(1e-4)
    # Use a small uniform floor so a handful of outliers cannot monopolize the budget.
    weights = weights + weights.mean() * 0.25
    weights[core] = 0
    g = torch.Generator(device=y.device).manual_seed(seed)
    extra = torch.multinomial(weights, k - a, replacement=False, generator=g)
    return torch.cat((core, extra)).sort().values


def choose_active(keys: Tensor, y: Tensor, k: int, seed: int, criterion: str) -> Tensor:
    """Select K actual rows without replacement, never reading queries or their labels."""
    if len(y) != len(keys) or not 1 <= k <= len(y):
        raise ValueError("Expected a valid support set and budget")
    with torch.autocast(device_type=keys.device.type, enabled=False):
        normalized = F.normalize(keys.float(), dim=-1)
        if criterion == "cells":
            sample = stratified_indices(y, k, seed)
            return _balanced_cells(normalized, y, sample, seed)
        if criterion in ("coverage", "conflict"):
            return _disputed(normalized, y, k, seed, criterion)
        raise ValueError("Unknown active-row criterion")
