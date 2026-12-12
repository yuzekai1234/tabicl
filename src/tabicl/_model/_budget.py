"""Estimate the value of deeper coverage without performing a deep pilot.

An inexpensive, supervised neighbor model is evaluated on disjoint support
probes at several context fractions. These losses are proxies for the deep
model's sensitivity. No claim of per-table risk control is intended.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ._active import cyclic_indices
from ._metric import MetricMemory


# ---- Pilot estimates
@dataclass(frozen=True)
class BudgetChoice:
    """One support-only decision. Gains are measured in nats on pilot probes."""

    active: int
    skill: float = 0.0
    missed: float = 0.0
    stderr: float = 0.0
    probes: int = 0


def _per_query_loss(index: MetricMemory, x: Tensor, y: Tensor, size: int, seed: int, repeats: int) -> Tensor:
    """Use the same feature geometry at all pilot context sizes."""
    if size == len(index.labels):
        logits = index.lookup(x).complete.log().mean(1)
    else:
        votes = []
        for r in range(repeats):
            ids = cyclic_indices(index.labels, size, seed, r)
            subset = MetricMemory(
                index.bank[ids], index.labels[ids], index.classes, index.mean, index.scale, index.precision,
            )
            votes.append(subset.lookup(x).complete.log().mean(1))
        logits = torch.stack(votes).mean(0)
    return F.cross_entropy(logits, y.long(), reduction="none")


def _uncertainty(v: Tensor) -> tuple[float, float]:
    std, mean = torch.std_mean(v, correction=0)
    return float(mean), float(std) / math.sqrt(len(v))


def _choose(
    cap: int, prior: Tensor, full: Tensor, pilots: dict[int, Tensor],
) -> BudgetChoice:
    """Use the smallest nested budget within one estimated SE of the full score.

    Fall back to the cap when this table's local model has no visible skill.
    Compare uncertainty over independent probes, not over nuisance resamplings.
    """
    skill, uncertainty = _uncertainty(prior - full)
    selected = cap
    if skill > uncertainty:
        for k in sorted(pilots):
            if k < (cap + 1) // 2 or k >= cap:
                continue
            gain, se = _uncertainty(pilots[k] - full)
            if gain <= se:
                selected = k
                break
    missed, stderr = _uncertainty(pilots[selected] - full)
    return BudgetChoice(selected, skill, missed, stderr, len(full))


@torch.no_grad()
def profile_budgets(
    x: Tensor,
    labels: Tensor,
    classes: int,
    caps: list[int],
    seed: int,
    repeats: int = 4,
) -> dict[int, BudgetChoice]:
    """Select among 50%, 75% and 100% of each cap, once per support table.

    Parameters
    ----------
    x : Tensor of shape (N, features)
        The support-only portion of the first preprocessing view.
    labels : Tensor of shape (N,)
        Aligned native training class IDs.
    classes : int
        Number of training classes.
    caps : list of int
        Hard per-view limits. Inputs with N <= cap retain the dense path.
    seed : int
        Seed determined before sampling queries.
    repeats : int, default=4
        Number of stratified rotating views in the shallow pilot.
    """
    n = len(labels)
    if (not caps or min(caps) <= 0 or repeats <= 0 or x.ndim != 2 or x.size(0) != n or not n
            or labels.ndim != 1 or classes < 2):
        raise ValueError("Expected aligned support inputs and positive budgets")
    choices = {k: BudgetChoice(min(k, n)) for k in caps}
    grids = {k: sorted({(k + 1) // 2, (3 * k + 3) // 4, k}) for k in caps if 1 < k < n}
    if not grids or n < 512:
        return choices
    with torch.autocast(x.device.type, enabled=False):
        gen = torch.Generator(device=x.device).manual_seed(seed + 111)
        perm = torch.randperm(n, generator=gen, device=x.device)
        b = min(1024, n // 5)
        q, train = perm[:b], perm[b:]
        index = MetricMemory.fit(x[train], labels[train], classes, seed)
        prior_probs = (torch.bincount(index.labels, minlength=classes).float() + 1) / (n - b + classes)
        prior = -prior_probs[labels[q].long()].log()
        full = _per_query_loss(index, x[q], labels[q], n - b, seed, repeats)
        pilots = {}
        for k in sorted(set().union(*grids.values())):
            # Same coverage ratio on the smaller in-pilot reference set.
            size = max(1, round(k * (n - b) / n))
            pilots[k] = _per_query_loss(index, x[q], labels[q], size, seed, repeats)
        for cap, grid in grids.items():
            choices[cap] = _choose(cap, prior, full, {k: pilots[k] for k in grid})
    return choices
