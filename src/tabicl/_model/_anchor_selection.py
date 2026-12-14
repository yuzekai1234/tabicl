"""Constrain importance selection within class-conditional support strata.

Classes can retain the right counts while reversing their feature association
if every small neighborhood selects its hardest example. Use one real
representative per quantile cell of a support-only ordering, then prioritize
deletion influence *within* that cell. No new statistics enter the deep model.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ._active import cyclic_indices
from ._metric import MetricMemory
from ._support_value import _contest, row_value


SELECTORS = ("sample", "impact", "blend", "fisher", "spread", "priority", "ridge")


def support_bank(x: Tensor, y: Tensor, classes: int, seed: int) -> MetricMemory:
    """Force the column-major training layout, independent of appended query count.

    A strided support prefix can change GPU standardization by one unit in the
    last place. With many tied integer features this can alter the identities
    of nearest neighbors and the outcome of deletion contests.
    """
    return MetricMemory.fit(x.T.contiguous().T, y, classes, seed, steps=0)


# ---- Stable within-class stratification
def _class_score(z: Tensor, labels: Tensor, classes: int, ridge: bool) -> Tensor:
    """Return the true-class linear discriminant for each labeled support."""
    votes = torch.nn.functional.one_hot(labels, classes).float()
    target = votes - votes.mean(0)
    weight = (z.T @ target) / len(z)
    if ridge:
        gram = (z.T @ z) / len(z)
        gram.diagonal().add_(.1)
        weight = torch.linalg.solve(gram, weight)
    return (z @ weight).gather(1, labels[:, None]).squeeze(1)


def _spread(z: Tensor, gen: torch.Generator) -> Tensor:
    """Order support rows by interleaved bits of localized principal coordinates."""
    scale = min(4, z.size(1))
    axes = torch.randn(z.size(1), scale, generator=gen, device=z.device)
    for _ in range(3):
        axes = torch.linalg.qr(z.T @ (z @ axes), mode="reduced").Q
    values = z @ axes
    # Interleave fractional ranks to avoid allocating exponentially many cells.
    rank = values.argsort(dim=0, stable=True).argsort(0)
    bits = 10
    integer = rank * (1 << bits) // len(z)
    positions = torch.arange(bits, device=z.device)
    digits = (integer[:, :, None] >> positions) & 1
    dest = positions[None, :] * scale + torch.arange(scale, device=z.device)[:, None]
    return (digits << dest).sum((1, 2))


def _strata(
    y: Tensor, picked: Tensor, statistic: Tensor, score: Tensor, generator: torch.Generator,
) -> Tensor:
    """Use complete, nonoverlapping class-conditional cells with one row per cell."""
    n, k = len(y), len(picked)
    perm = torch.randperm(n, generator=generator, device=y.device)
    ordered = perm[statistic[perm].argsort(stable=True)]
    order = ordered[y[ordered].argsort(stable=True)]
    labels = y[order]
    sizes = torch.bincount(labels)
    quotas = torch.bincount(y[picked], minlength=len(sizes))
    ids = torch.arange(n, device=y.device)
    rank = ids - (sizes.cumsum(0) - sizes)[labels]
    group = (quotas.cumsum(0) - quotas)[labels] + rank * quotas[labels] // sizes[labels]
    # Candidates with quota zero are routed to an extra, discarded cell.
    group = group.masked_fill(quotas[labels] == 0, k)
    value = score[order]
    best = value.new_full((k + 1,), -torch.inf).scatter_reduce_(0, group, value, reduce="amax")
    # Use a seeded tie break, even when the entire stratum has zero score.
    tie = torch.randperm(n, generator=generator, device=y.device)
    inverse = tie.argsort()
    first = ids.new_full((k + 1,), n).scatter_reduce_(
        0, group, torch.where(value == best[group], tie, n), reduce="amin",
    )
    return order[inverse[first[:k]]].sort().values


@torch.no_grad()
def select_anchors(bank: Tensor, y: Tensor, classes: int, k: int, seed: int, rule: str) -> Tensor:
    """Choose K real support IDs without access to prediction features or labels."""
    if rule not in SELECTORS or y.shape != (len(bank),) or not 1 <= k <= len(y) or bank.ndim != 2:
        raise ValueError("Invalid anchor selection")
    y = y.long()
    picked = cyclic_indices(y, k, seed, 0)
    if rule == "sample" or k == len(y):
        return picked
    with torch.autocast(bank.device.type, enabled=False):
        z = bank.float()
        score = row_value(z, y, classes, "value", seed)
        if rule in ("impact", "blend"):
            return _contest(y, picked, score, seed + 17, priority=1. if rule == "impact" else .25)
        gen = torch.Generator(device=y.device).manual_seed(seed + 17)
        if rule in ("ridge", "fisher"):
            statistic = _class_score(z, y, classes, ridge=rule == "ridge")
        elif rule == "spread":
            statistic = _spread(z, gen)
        else:
            # Preserve the influence histogram itself.
            statistic = score
        return _strata(y, picked, statistic, score, gen)
