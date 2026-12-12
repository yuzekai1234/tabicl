"""Sample a calibration fold before selection and search a conditional rank index.

Rank neighborhoods along one feature can discard information when many rows
share the same value. Pick the primary order on labeled bank rows. Test each
other feature as a secondary, within-tie order using an internal support
split. A separate outer calibration fold controls the strength of retrieval.
Neither the secondary order nor the primary order is obtained from queries.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ._anchor_calibration import _rank_terms
from ._anchor_memory import _complement
from ._anchor_selection import select_anchors, support_bank
from ._axis_regions import column_scale_gain
from ._rank_memory import _bounds


# ---- A support-only calibration fold before the choice of K anchors
def reserve(n: int, k: int, seed: int, limit: int, device: torch.device) -> Tensor:
    """Select probe indices by shape only, leaving enough rows for deep anchors."""
    if not 1 <= k < n or limit < 1:
        raise ValueError("A positive holdout and at least one remaining row are required")
    gen = torch.Generator(device=device).manual_seed(seed + 1)
    count = min(limit, max(1, (n - k) // 3))
    return torch.randperm(n, generator=gen, device=device)[:count].sort().values


@torch.no_grad()
def reserved_selection(
    x: Tensor, y: Tensor, classes: int, k: int, seed: int, limit: int, rule: str,
) -> tuple[Tensor, Tensor]:
    """Do not use any calibration features or labels in the selection policy."""
    probes = reserve(len(y), k, seed, limit, y.device)
    visible = _complement(probes[None], len(y))[0]
    memory = support_bank(x[visible], y[visible], classes, seed)
    ids = select_anchors(memory.bank, memory.labels, classes, k, seed, rule)
    return visible[ids], probes


# ---- Lexicographic lookup without mixing in production ranks
def _ordered_pairs(x: Tensor, primary: int) -> Tensor:
    """Return dense, tie-preserving rank codes for all secondary orders.

    Each candidate order uses two stable sorts. Equal primary and secondary
    values share a single integer. Only dense ranks are converted to FP32.
    """
    n, d = x.shape
    if not 0 <= primary < d or not 1 <= n < 2**24:
        raise ValueError("Expected a supported shape and primary column")
    a = x[:, primary]
    values = []
    for block in x.T.split(max(1, (1 << 22) // n)):
        secondary = block.argsort(dim=1, stable=True)
        perm = secondary.gather(1, a[secondary].argsort(dim=1, stable=True))
        first, second = a[perm], block.gather(1, perm)
        change = (first[:, 1:] != first[:, :-1]) | (second[:, 1:] != second[:, :-1])
        rank = torch.nn.functional.pad(change, (1, 0)).cumsum(1, dtype=torch.float32)
        values.append(torch.empty_like(rank).scatter_(1, perm, rank))
    return torch.cat(values).T


def _encode(bank: Tensor, query: Tensor) -> tuple[Tensor, Tensor]:
    """A missing primary value falls between consecutive observed tie groups.

    Integer codes stay exact for large support sets. Query rows are transformed
    solely using the two support-derived empirical distributions.
    """
    if bank.size(1) != 2 or query.size(1) != 2:
        raise ValueError("Expected two ordinal coordinates")
    order = bank.T.contiguous().sort(1).values
    stride = 2 * len(bank) + 2

    def code(x: Tensor) -> Tensor:
        left, right = _bounds(order, x)
        rank = 2 * left + (right > left).long()
        return (rank[0] * stride + rank[1])[:, None]

    return code(bank), code(query)


@dataclass
class ConditionalOrder:
    """Support-selected pair of features, with the training gain stored for audits."""

    first: int
    second: int
    detail: float
    level: float

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, y: Tensor, classes: int, seed: int, first: int) -> ConditionalOrder:
        """Use held-out support log scores to resolve ties on a primary coordinate."""
        level, detail = column_scale_gain(_ordered_pairs(x, first), y, classes, seed + 9)
        best = int(detail.argmax())
        return cls(first, best, float(detail[best]), float(level[best]))

    def terms(self, x: Tensor, y: Tensor, query: Tensor, classes: int) -> dict[str, Tensor]:
        """Return class-centered local evidence with boundary ties intact."""
        coords = [self.first, self.second]
        bank, targets = _encode(x[:, coords], query[:, coords])
        basis = _rank_terms(bank, y, targets, classes, 0)
        return {name.replace("axis", "pair"): values for name, values in basis.items()}
