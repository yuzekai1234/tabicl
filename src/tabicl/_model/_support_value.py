"""Which real support rows should be retained for deep interactions?

Measure a row's contribution to a shallow leave-one-out classifier. Deletion
keeps the original kernel fixed and renormalizes on the surviving neighbors.
Value, utility and visit counts are separate, testable selection policies.
Labels are used only on the support side. Allocation preserves the class
counts of a stratified draw within every region exactly.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ._neighborhood_cut import _neighbors
from ._axis_regions import AxisRegions
from ._order_value import order_value
from ._partition import Partition


# ---- Cheap support-side proxy
THINNING = ("visits", "value", "utility", "isolated")


def _contribution(near: Tensor, row_labels: Tensor, labels: Tensor, classes: int, criterion: str) -> Tensor:
    """Return the contribution of each retrieved sample to each probe."""
    k = near.size(1)
    rank = torch.arange(1, k + 1, device=near.device).float().reciprocal()
    if criterion == "visits":
        return rank[None].expand_as(near)
    if criterion not in ("value", "utility"):
        raise ValueError("Unsupported neighborhood criterion")
    # A uniform pseudo-observation prevents an undefined posterior after
    # deleting the only neighbor with a matching label.
    counts = (F.one_hot(labels[near], classes).float() * rank[None, :, None]).sum(1) + 1. / classes
    z = rank.sum() + 1.
    p = counts / z
    if criterion == "value":
        # ||p - p_without_i||^2 = (a_i / (Z - a_i))^2 ||e_i - p||^2.
        error = (1 + p.square().sum(1, keepdim=True) - 2 * p.gather(1, labels[near])).clamp_min(0.)
        return error * (rank / (z - rank)).square()
    correct = counts.gather(1, row_labels[:, None])
    removed = correct - (labels[near] == row_labels[:, None]).float() * rank
    return (correct / z).log() - (removed / (z - rank)).log()


@torch.no_grad()
def row_value(
    bank: Tensor,
    labels: Tensor,
    classes: int,
    criterion: str,
    seed: int,
    probes: int = 8192,
) -> Tensor:
    """Measure local value by temporarily hiding the labels of sampled probes.

    The 8192-probe bound keeps distance work linear in N at large scales.
    The memory cost is bounded by score tiles in _neighbors.
    """
    if criterion not in THINNING or len(bank) < 2 or len(bank) != len(labels) or probes <= 0:
        raise ValueError("Invalid shallow row value request")
    y = labels.long()
    gen = torch.Generator(device=bank.device).manual_seed(seed)
    picks = torch.randperm(len(y), generator=gen, device=y.device)[:probes]
    total = torch.zeros(len(bank), device=bank.device)
    with torch.autocast(bank.device.type, enabled=False):
        near = _neighbors(bank.float(), picks)
        value = _contribution(near, y[picks], y, classes, "visits" if criterion == "isolated" else criterion)
        # Preserve a fixed reduction order for exact ties in class contests.
        # GPU scatter_add_ may change the last bit across independent trials.
        dest, perm = near.flatten().sort(stable=True)
        unique, lengths = torch.unique_consecutive(dest, return_counts=True)
        total[unique] = torch.segment_reduce(value.flatten()[perm], "sum", lengths=lengths)
    return -total if criterion == "isolated" else total


# ---- Quota-preserving decisions
def _contest(labels: Tensor, picked: Tensor, score: Tensor, seed: int, priority: float = 1.) -> Tensor:
    """Drop one low-value row per random class-conditional group.

    A small removal budget gives larger groups, avoiding a brittle single
    global score cutoff. For a budget below half use the reverse policy,
    retaining one high-value row per group. Ties use the seeded permutation.
    """
    if not 0 <= priority <= 1:
        raise ValueError("Expected a contest priority probability")
    n = len(labels)
    ids = torch.arange(n, device=labels.device)
    if len(picked) == n:
        return ids
    gen = torch.Generator(device=labels.device).manual_seed(seed)
    perm = torch.randperm(n, generator=gen, device=labels.device)
    order = perm[labels[perm].argsort(stable=True)]
    y = labels[order].long()
    counts = torch.bincount(y)
    quota = torch.bincount(labels[picked].long(), minlength=len(counts))
    keep_one = quota * 2 <= counts
    ngroups = torch.minimum(quota, counts - quota).clamp_min(1)
    within = ids - (counts.cumsum(0) - counts)[y]
    contest = (ngroups.cumsum(0) - ngroups)[y] + within * ngroups[y] // counts[y]
    # Smaller value wins deletion; higher value wins retention. Break ties
    # by first position within the seeded classwise permutation.
    value = torch.where(keep_one[y], -score[order], score[order])
    if priority < 1.:
        # Contest-wide randomization preserves the per-class quota. A zero
        # score resolves the group by its first position in the random order.
        guided = torch.rand(n, device=labels.device, generator=gen) < priority
        value = value.masked_fill(~guided[contest], 0.)
    best = score.new_full((n,), torch.inf).scatter_reduce_(0, contest, value, reduce="amin")
    chosen = ids.new_full((n,), n).scatter_reduce_(
        0, contest, torch.where(value == best[contest], ids, n), reduce="amin",
    )
    retain = (chosen[contest] == ids) == keep_one[y]
    retain = (retain & (quota[y] > 0)) | (quota[y] == counts[y])
    return order[retain].sort().values


@torch.no_grad()
def thin_partition(plan: Partition, criterion: str) -> Partition:
    """Replace a stratified draw with a draw of equal size and identical class counts."""
    layout = plan.layout
    n, k = len(layout.owner), plan.ids.size(1)
    if k * layout.groups > n or criterion not in (*THINNING, "matched"):
        raise ValueError("Thinning only accepts disjoint contexts with G*K <= N")
    if criterion == "matched" and isinstance(layout, AxisRegions):
        value = order_value(layout)
    else:
        method = "value" if criterion == "matched" else criterion
        value = row_value(layout.index.bank, layout.index.labels, layout.index.classes, method, layout.seed)
    all_ids = torch.arange(n, device=value.device)
    parts = []
    for i, selected in enumerate(plan.ids):
        region = all_ids[layout.owner == i]
        picked = torch.searchsorted(region, selected.contiguous())
        if not (layout.owner[selected] == i).all():
            raise ValueError("Input context contains an external support")
        choice = _contest(layout.index.labels[region], picked, value[region], layout.seed + 17 + i)
        parts.append(region[choice])
    return Partition(layout, torch.stack(parts))
