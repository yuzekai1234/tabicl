"""Exchange label evidence through shallow, supervised addresses before deep ICL.

Only U can choose the thresholds. An anchor receives the other labels at
each of its addresses, never its own. The query side uses the same lookup
without self-subtraction. K, calibration, queries and U are kept separate.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from tabicl._model._anchor_boost import ResidualTables
from tabicl._model._anchor_leaf import _leaf_indices


# ---- Sparse sufficient statistics at fixed addresses
def _lookup(code: Tensor, y: Tensor, classes: int, cells: int, query: Tensor) -> Tensor:
    """Compute one empirical class histogram per address and tree."""
    size = cells * classes
    offset = torch.arange(len(code), device=code.device)[:, None] * cells
    index = (code + offset) * classes + y.long()[None]
    bins = torch.zeros(len(code) * size, device=code.device, dtype=torch.float)
    bins.scatter_add_(0, index.flatten(), torch.ones_like(index, dtype=bins.dtype).flatten())
    return bins.view(-1, classes)[query + offset]


@dataclass
class AddressPosteriors:
    """Honest active-only, omitted-only, mixed and permuted-omission class probabilities."""

    active: Tensor
    omitted: Tensor
    joint: Tensor
    shuffled: Tensor
    rescaled: Tensor


@torch.no_grad()
def aggregate(
    active_y: Tensor,
    other_y: Tensor,
    permuted_y: Tensor,
    target: Tensor,
    omitted: Tensor,
    classes: int,
    leaves: int,
    mass: float,
) -> AddressPosteriors:
    """Integrate class statistics over T sparse support partitions.

    Parameters
    ----------
    target : Tensor of shape (trees, K + P + Q)
        Address of each active, probe and external query row, in that order.
    omitted : Tensor of shape (trees, U)
        Address of every other non-probe support.
    mass : float
        Uniform pseudo-count per occupied or empty leaf, across classes.
    """
    k = len(active_y)
    if (target.ndim != 2 or omitted.shape != (len(target), len(other_y)) or not len(target)
            or not 0 < k < target.size(1) or not len(other_y) or classes < 2 or mass <= 0
            or other_y.shape != permuted_y.shape or active_y.ndim != 1 or other_y.ndim != 1):
        raise ValueError("Incompatible support addresses or smoothing")
    # Exclude the focal active observation from the class prior as well.
    hot = F.one_hot(active_y.long(), classes).float()
    global_k = hot.sum(0)
    global_u = torch.bincount(other_y.long(), minlength=classes).float()
    ratio = (global_k + global_u + 1.) / (global_u + 1.)
    ratio_k = (global_k + global_u + 1. - hot) / (global_u + 1.)

    def smooth(data: Tensor) -> Tensor:
        return (data + mass / classes) / (data.sum(-1, keepdim=True) + mass)

    # Bound intermediate retrieval size for native multiclass query counts.
    step = max(1, (1 << 21) // (target.size(1) * classes))
    output = [hot.new_zeros(target.size(1), classes) for _ in range(5)]
    for current, other in zip(target.split(step), omitted.split(step)):
        a = _lookup(current[:, :k], active_y, classes, leaves, current)
        a[:, :k] -= hot[None]
        b = _lookup(other, other_y, classes, leaves, current)
        shuffle = _lookup(other, permuted_y, classes, leaves, current)
        rescaled = b * ratio
        rescaled[:, :k] = b[:, :k] * ratio_k
        for acc, table in zip(output, (a, b, a + b, a + shuffle, rescaled)):
            acc.add_(smooth(table).sum(0))
    return AddressPosteriors(*(v / len(target) for v in output))


@torch.no_grad()
def retrieve(
    tree: ResidualTables,
    active_y: Tensor,
    x: Tensor,
    other: Tensor,
    other_y: Tensor,
    seed: int,
    mass: float,
) -> AddressPosteriors:
    """Form sparse messages with O(T times (N+Q)) addresses and no U by K scores."""
    target = torch.stack(list(_leaf_indices(tree, x)))
    omitted = torch.stack(list(_leaf_indices(tree, other)))
    rng = torch.Generator(device=x.device).manual_seed(seed + 7)
    random_y = other_y[torch.randperm(len(other_y), generator=rng, device=x.device)]
    return aggregate(active_y, other_y, random_y, target, omitted, tree.tables.size(2), tree.tables.size(1), mass)
