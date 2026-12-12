"""Fixed-budget class allocation using a capped power of observed frequency.

If a class estimate of a population mean has variance proportional to
1/q - 1/m, the continuous minimizer of the sum weighted by m is proportional
to sqrt(m), subject to q <= m and a total slot constraint. This is a proxy,
not an assumption about the loss surface of the frozen transformer.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from ._anchor_memory import _complement


# ---- Continuous relaxation followed by bounded integer apportionment
def _apportion(counts: list[int], k: int, power: float) -> list[int]:
    if (not 0 <= power <= 1 or not 1 <= k <= sum(counts) or min(counts) < 0):
        raise ValueError("Invalid exponent or support quota")
    weights = [float(m**power) if m else 0. for m in counts]
    if k < sum(m > 0 for m in counts):
        raise ValueError("Budget cannot represent each observed class")
    # Solve sum_c min(m_c, max(1, t * m_c^power)) = k.
    lo, hi = 0., float(k)
    for _ in range(48):
        value = (lo + hi) / 2
        trial = [min(m, max(1., w * value)) for m, w in zip(counts, weights)]
        if sum(trial) > k:
            hi = value
        else:
            lo = value
    quota = [min(m, max(1., w * lo)) for m, w in zip(counts, weights)]
    out = list(map(math.floor, quota))
    eligible = [j for j, m in enumerate(counts) if out[j] < m]
    # The caller supplies classes in first-occurrence order, a permutation-invariant tie break.
    order = sorted(eligible, key=lambda j: quota[j] - out[j], reverse=True)
    for j in order[:k - sum(out)]:
        out[j] += 1
    if sum(out) != k or any(q > m for q, m in zip(out, counts)):
        raise RuntimeError("Infeasible integer allocation")
    return out


@torch.no_grad()
def power_quota(labels: Tensor, ids: Tensor, probes: Tensor, classes: int, seed: int, power: float) -> Tensor:
    """Minimize edits to the original support set with known class capacities."""
    if (not len(ids) or ids.ndim != 1 or probes.ndim != 1 or labels.ndim != 1
            or torch.cat((ids, probes)).unique().numel() != len(ids) + len(probes)
            or classes < 2):
        raise ValueError("Require a distinct set of real active and calibration IDs")
    device = ids.device
    gen = torch.Generator(device=device).manual_seed(seed + 809)
    y = labels.long()
    visible = _complement(probes[None], len(y))[0]
    unused = _complement(torch.cat((ids, probes))[None], len(y))[0]
    counts = torch.bincount(y[visible], minlength=classes)
    first = ids.new_full((classes,), len(labels)).scatter_reduce_(0, y[visible], visible, reduce="amin")
    order = first.argsort(stable=True)
    target = torch.empty_like(counts)
    target[order] = ids.new_tensor(_apportion(counts[order].tolist(), len(ids), power))
    before = torch.bincount(y[ids], minlength=classes)

    def chosen(rows: Tensor, take: Tensor) -> Tensor:
        count = torch.bincount(y[rows], minlength=classes)
        perm = rows[torch.randperm(len(rows), device=device, generator=gen)]
        perm = perm[y[perm].argsort(stable=True)]
        offset = (count.cumsum(0) - count)[y[perm]]
        return perm[torch.arange(len(rows), device=device) - offset < take[y[perm]]]

    insert = chosen(unused, (target - before).clamp_min(0))
    retain = chosen(ids, target.minimum(before))
    return torch.cat((insert, retain)).sort().values
