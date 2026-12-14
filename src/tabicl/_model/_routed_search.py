"""Tile the full-memory neighbor search and separate retrieval from voting.

A score tile can be much larger than the retained 32 neighbors. Keep only
indices across tiles. No approximate index or lower precision is used.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ._metric import MetricMemory


# ---- Shallow memory
def score_cells(bank: Tensor) -> int:
    """Allow a 256 MiB FP32 score buffer on large GPUs, 16 MiB elsewhere."""
    if bank.is_cuda and torch.cuda.get_device_properties(bank.device).total_memory >= 32 * 2**30:
        return 1 << 26
    return 1 << 22


@torch.no_grad()
def nearest_keys(
    bank: Tensor,
    queries: Tensor,
    size: int,
    cells: int,
    exclude: Tensor | None = None,
    precision: Tensor | None = None,
) -> Tensor:
    """Retrieve top scoring rows by weighted squared distance, in bounded tiles.

    Parameters
    ----------
    bank : Tensor of shape (N, D)
        Standardized memory keys.
    queries : Tensor of shape (Q, D)
        Independently standardized queries, using memory statistics.
    size : int
        Requested number of neighbors.
    cells : int
        Bound on the number of elements in a score tile when N <= cells.
    exclude : Tensor of shape (Q,), optional
        Index of each probe itself in the bank to remove for leave-one-out.
    precision : Tensor of shape (D,), optional
        Per-feature positive constant multiplying squared distances.
    """
    neighbors = min(len(bank) - int(exclude is not None), size)
    if (min(neighbors, cells, len(queries)) <= 0 or bank.ndim != 2 or queries.ndim != 2
            or queries.size(1) != bank.size(1) or exclude is not None and exclude.shape != (len(queries),)):
        raise ValueError("Expected nonempty compatible query and bank matrices")
    with torch.autocast(bank.device.type, enabled=False):
        weighted = bank if precision is None else bank * precision
        bias = -(weighted * bank).sum(1)
        width = max(1, cells // len(bank))
        found = []
        for i, part in enumerate(queries.split(width)):
            scores = torch.addmm(bias, part, weighted.T, alpha=2)
            if exclude is not None:
                scores.scatter_(1, exclude[i * width:(i + 1) * width, None], -torch.inf)
            found.append(scores.topk(neighbors, dim=1).indices)
            del scores
        return torch.cat(found)


@torch.no_grad()
def region_votes(
    index: MetricMemory,
    owner: Tensor,
    queries: Tensor,
    groups: int,
    views: int,
    neighbors: int,
    uniform: float,
    cells: int,
    membership: Tensor | None = None,
) -> Tensor:
    """Reduce neighbor memberships once per row block, independent of score tiling."""
    if (not 0 <= uniform <= 1 or groups < 1 or views % groups or views < groups
            or membership is not None and membership.shape != (len(owner), views)):
        raise ValueError("Expected compatible memberships and valid smoothing")
    with torch.autocast(queries.device.type, enabled=False):
        z = ((queries.float() - index.mean) / index.scale).clamp(-6, 6)
        rows = nearest_keys(index.bank, z, neighbors, cells, precision=index.precision)
        rank = torch.arange(1, rows.size(1) + 1, device=z.device).float().reciprocal()
        rank = rank / rank.sum()
        rep = views // groups if membership is None else 1
        eye = torch.eye(groups, device=z.device) if membership is None else None
        result = []
        for part in rows.split(max(1, (1 << 22) // (rows.size(1) * views))):
            votes = eye[owner[part]] if membership is None else membership[part]
            mass = (votes * rank[None, :, None]).sum(1)
            result.append((1 - uniform) * mass.repeat(1, rep) / rep + uniform / views)
        return torch.cat(result)
