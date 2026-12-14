"""Rank windows where active rows at a tied address cannot see each other's labels.

Used by study_selective_tied_address.py. Keys, cut positions and multiscale ranges
are functions of X alone once the one or two input columns have been selected.
Column selection must not use active labels. The corrected estimator uses
the same rule for the corresponding support rows and any external query.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_index import WindowIndex, _code


# ---- Support addresses
def _bounds(index: WindowIndex, x: Tensor) -> tuple[Tensor, Tensor]:
    feature = torch.stack([x[:, j] for j in index.columns], dim=1)
    target = feature.T.contiguous() if index.order is None else _code(index.order, feature)
    return torch.searchsorted(index.values, target), torch.searchsorted(index.values, target, right=True)


def within_key(keys: Tensor, seed: int) -> Tensor:
    """Permute active rows inside exact feature-address groups and nowhere else."""
    if keys.ndim != 1 or not len(keys):
        raise ValueError("Expected active key ranks")
    gen = torch.Generator(device=keys.device).manual_seed(seed + 1028)
    draw = torch.randperm(len(keys), device=keys.device, generator=gen)
    result = torch.empty_like(draw)
    result[keys.argsort(stable=True)] = draw[keys[draw].argsort(stable=True)]
    return result


# ---- Hold window boundaries fixed; subtract only active-label contributions
def excluded(
    index: WindowIndex, x: Tensor, active_labels: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return self-excluded, group-excluded, shared-key ranks and collision sizes.

    The first K rows of x correspond to the active labels. The single bank
    contains U and exactly those K rows. Fixed boundaries are important:
    unlike physical deletion, neither intervention changes which adjacent
    feature values are retrieved. External queries use the same shared-key
    subtraction as supports in the second intervention.
    """
    k, c, n = len(active_labels), index.prefix.size(1), index.values.size(1)
    if active_labels.shape != (k,) or not 0 < k < n or len(x) < k:
        raise ValueError("Expected ordered active labels and a nonempty omitted set")
    left, right = _bounds(index, x)
    keys = left[0, :k]
    hot = F.one_hot(active_labels.long(), c).float()
    active = hot.new_zeros((n + 1, c)).index_add_(0, keys, hot)
    shared = active[left[0]] * (left < right).T
    size = shared[:k].sum(1)
    start = ((left + right - index.widths) // 2).clamp_min_(0).minimum(n - index.widths)
    end = (start + index.widths).maximum(right)
    start = start.minimum(left)
    ordered = index.values[0]
    first = torch.searchsorted(ordered, ordered[start])
    last = torch.searchsorted(ordered, ordered[end - 1], right=True)
    full = index.prefix[last] - index.prefix[first]
    single = full.clone()
    single[:, :k] -= hot[None]

    def logits(counts: Tensor) -> Tensor:
        return _center((counts + 1. / c).log()).permute(1, 2, 0)

    return logits(single), logits(full - shared[None]), keys, size
