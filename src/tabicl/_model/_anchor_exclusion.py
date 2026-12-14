"""Subtract each active row from a single shared address book.

The metric, ordering and shallow score calibration have already been
learned on U alone. Active labels can now contribute to other addresses.
Neighbors are distinct feature vectors. If a vector has multiple copies,
only its label distribution changes when removing the current record.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_calibration import _center
from ._anchor_distinct import DistinctIndex
from ._anchor_equality import equality_group
from ._anchor_index import WindowIndex, _code


# ---- Rank histograms on a virtual array with one record removed per read
@torch.no_grad()
def rank_without_self(index: WindowIndex, x: Tensor, hot: Tensor) -> Tensor:
    """Match rebuilding each tie-preserving range after deleting its own row."""
    selected = torch.stack([x[:, j] for j in index.columns], dim=1)
    target = selected.T.contiguous() if index.order is None else _code(index.order, selected)
    left = torch.searchsorted(index.values, target)
    right = torch.searchsorted(index.values, target, right=True) - 1
    n = index.values.size(1) - 1
    if not n:
        raise ValueError("Expected at least one other row")
    widths = index.widths.clamp_max(n)
    start = ((left + right - widths) // 2).clamp_min_(0).minimum(n - widths)
    end = (start + widths).maximum(right)
    start = start.minimum(left)
    # Delete at the left edge of a run of equals. The class correction
    # below uses the actual label irrespective of the position in that run.
    values = index.values[0]
    low = values[start + (start >= left).long()]
    high = values[end - 1 + (end > left).long()]
    first = torch.searchsorted(values, low)
    last = torch.searchsorted(values, high, right=True)
    contains = ((first <= left) & (left < last)).unsqueeze(-1)
    counts = index.prefix[last] - index.prefix[first] - hot[None] * contains
    return _center((counts + 1. / hot.size(1)).log()).permute(1, 2, 0)


# ---- Correct ties and replace a deleted singleton by the next distinct key
@torch.no_grad()
def _neighbors(index: DistinctIndex, x: Tensor) -> Tensor:
    raw = x if index.mapping is None else index.mapping.apply(x)
    if index.inverted is not None:
        return index.inverted.search(raw, 65, 16)
    # The explicit search is for small test banks only.
    if len(index.weights) > 4096:
        raise ValueError("Large banks require bounded inverted lookup")
    z = ((raw.float() - index.mean) / index.scale).clamp(-6, 6)
    distances = torch.addmm(index.bias, z, index.weights.T, alpha=2)
    return distances.topk(min(len(index.weights), 65), dim=1).indices


@torch.no_grad()
def _tallies(index: DistinctIndex, near: Tensor, own: Tensor, hot: Tensor) -> Tensor:
    tied = index.tied
    size = tied.mass[own]
    removed = size == 1
    adjusted = ((tied.full[own] * size[:, None]).round() - hot) / (size - 1.).clamp_min(1.)[:, None]
    match = near == own[:, None]
    votes = torch.where(match[..., None], adjusted[:, None], tied.full[near])
    result = []
    for rank in (1, 4, 16, 64):
        count = votes[:, :rank].sum(1)
        if rank < near.size(1):
            replace = removed & match[:, :rank].any(1)
            count = count + votes[:, rank] * replace[:, None]
        result.append(_center((count + 1. / hot.size(1)).log()))
    return torch.stack(result, -1)


@torch.no_grad()
def exclude_labels(index: DistinctIndex, ids: Tensor, labels: Tensor, counts: Tensor) -> dict[str, Tensor]:
    """Evaluate all non-tree features for active rows, excluding their own labels.

    Parameters
    ----------
    ids : Tensor
        Positions in the original address dictionary before collapsing ties.
    labels : Tensor
        Class IDs of these rows in exactly that order.
    counts : Tensor
        Raw total class counts in the dictionary, without smoothing.
    """
    if (index.mode != "unique" or index.windows is None or not len(ids) or ids.ndim != 1
            or labels.shape != ids.shape or counts.shape != (index.tied.full.size(1),)):
        raise ValueError("Expected ordered active labels and complete class counts")
    hot = F.one_hot(labels.long(), len(counts)).float()
    x = index.book.x[ids]
    near = _neighbors(index, x)
    pools = torch.cat([
        _tallies(index, block, self_ids, truth)
        for block, self_ids, truth in zip(near.split(4096), index.tied.inverse[ids].split(4096), hot.split(4096))
    ])
    windows = rank_without_self(index.windows, x, hot)
    exact = equality_group(index.book.counts(x) - hot, "label")
    features = {
        "deep": _center((counts.float()[None] + 1. - hot).log()),
        "exact1": exact[..., 0], "exact16": exact[..., 1],
    }
    features.update({f"pool{k}": pools[..., j] for j, k in enumerate((1, 4, 16, 64))})
    features.update({f"pair{k}": windows[..., j] for j, k in enumerate((2, 8, 32, 128))})
    return features
