"""Fit a balanced tree using only shallow leave-one-out support neighborhoods.

A short list of cuts is tested at each internal node. The full support keys
serve as the search database for a bounded number of probes. Query features,
query labels and Transformer outputs do not enter cut selection. The expensive
model sees the same number of real support rows for every candidate policy.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ._balanced_context import exchange_rows
from ._metric import MetricMemory
from ._partition import Partition
from ._regions import Regions


# ---- Neighborhood preservation criteria
RULES = ("retain", "evidence", "prior", "separate")


def _neighbors(x: Tensor, rows: Tensor, size: int = 32) -> Tensor:
    """Retrieve neighbors at bounded peak memory, excluding the probe's own row."""
    norm = x.square().sum(1)
    out = []
    for query in rows.split(max(1, (1 << 22) // len(x))):
        scores = torch.addmm(-norm, x[query], x.T, alpha=2)
        scores.scatter_(1, query[:, None], -torch.inf)
        out.append(scores.topk(min(size, len(x) - 1), dim=1).indices)
    return torch.cat(out)


def _evaluate_cuts(
    left: Tensor,
    labels: Tensor,
    rows: Tensor,
    near: Tensor,
    criterion: str,
) -> Tensor:
    """Compute loss for each proposed cut. Lower is better."""
    if criterion not in RULES:
        raise ValueError("Unknown probe objective")
    # labels are one-hot. left is (N, candidates), with exactly n_left true entries per column.
    match = (left[rows, None] == left[near]).float()
    weights = torch.arange(1, near.size(1) + 1, device=near.device).float().reciprocal()
    weights = weights / weights.sum()
    kept = match * weights[None, :, None]
    crossing = 1. - kept.sum(1).mean(0)
    if criterion == "retain":
        return crossing
    if criterion == "evidence":
        # A cut can retain many neighbors while dropping most examples of
        # one local class. Penalize displacement of the local posterior.
        target = labels[near]
        full = (target * weights[None, :, None]).sum(1, keepdim=True)
        counts = kept.transpose(1, 2) @ target
        smoothing = 1. / near.size(1)
        local = (counts + smoothing * labels.mean(0)) / (counts.sum(-1, keepdim=True) + smoothing)
        tv = 0.5 * (full - local).abs().sum(2)
        return crossing + tv.mean(0)
    counts = left.T.float() @ labels
    rest = labels.sum(0) - counts
    prior_gap = 0.5 * (F.normalize(counts, p=1, dim=1) - F.normalize(rest, p=1, dim=1)).abs().sum(1)
    # Include opposite signs to distinguish neighborhood preservation from
    # picking easy homogeneous regions purely by their target counts.
    return crossing + (1 if criterion == "prior" else -1) * prior_gap


def _cuts(x: Tensor, n_left: int, gen: torch.Generator, width: int) -> Tensor:
    """Propose random, principal-direction and axis-aligned median cuts."""
    z = x - x.mean(0)
    d = x.size(1)
    raw = torch.randn(d, width, generator=gen, device=x.device)
    pc = raw.clone()
    for _ in range(4):
        pc = F.normalize(z.T @ (z @ pc), dim=0)
    axes = torch.randperm(d, generator=gen, device=x.device)[:2 * width]
    values = torch.cat((z @ pc, z @ raw, z[:, axes]), dim=1)
    # A support table may be sorted by a hidden attribute. Resolve tied
    # projections by seeded random order instead of the input sequence.
    tie = torch.randperm(len(x), generator=gen, device=x.device)
    cut = tie[values[tie].argsort(dim=0, stable=True)[:n_left]]
    left = torch.zeros_like(values, dtype=torch.bool)
    left.scatter_(0, cut, True)
    return left


# ---- Support index
@torch.no_grad()
def neighborhood_partition(
    x: Tensor,
    y: Tensor,
    classes: int,
    groups: int,
    k: int,
    seed: int,
    criterion: str,
    probes: int = 768,
    width: int = 6,
) -> Partition:
    """Optimize the split geometry at fixed context sizes.

    Parameters
    ----------
    x : Tensor of shape (n, d)
        Preprocessed support features, with no incoming prediction rows.
    y : Tensor of shape (n,)
        Support labels in the current view's vocabulary.
    classes : int
        Size of that vocabulary.
    groups : int
        Number of balanced regions, a power of two.
    k : int
        Number of deep support rows per region.
    seed : int
        Seed controlling directions, ties, held-out probes and row sampling.
    criterion : {"retain", "evidence", "prior", "separate"}
        Choose cuts by neighborhood preservation alone, with a posterior
        change penalty, or discouraging/encouraging label shifts.
    probes : int, default=768
        Maximum number of sampled support probes in each subtree.
    width : int, default=6
        Number of random directions. At most four times this many cuts
        are compared at a node.

    Returns
    -------
    Partition
        One owner per full-table row plus one K-row context per owner.
    """
    n = len(x)
    if (criterion not in RULES or not 2 <= groups <= n or groups & (groups - 1)
            or not 0 < k <= n or min(width, probes) < 1):
        raise ValueError("Invalid neighborhood partition")
    index = MetricMemory.fit(x, y, classes, seed, steps=0)
    with torch.autocast(x.device.type, enabled=False):
        gen = torch.Generator(device=x.device).manual_seed(seed)
        labels = F.one_hot(y.long(), classes).float()
        nodes = [torch.arange(n, device=x.device)]
        for level in range(int(math.log2(groups))):
            new = []
            for j, node in enumerate(nodes):
                start = (2 * j) * n // (2 << level)
                middle = (2 * j + 1) * n // (2 << level)
                values = index.bank[node]
                candidates = _cuts(values, middle - start, gen, width)
                rows = torch.randperm(len(node), generator=gen, device=x.device)[:probes]
                near = _neighbors(values, rows)
                cost = _evaluate_cuts(candidates, labels[node], rows, near, criterion)
                mask = candidates.index_select(1, cost.argmin().view(1)).squeeze(1)
                new.extend((node[mask], node[~mask]))
            nodes = new
        owner = torch.empty(n, dtype=torch.long, device=x.device)
        for i, node in enumerate(nodes):
            owner[node] = i
        layout = Regions(index, owner, groups, groups, seed)
        return Partition(layout, exchange_rows(layout, k, 0.))
