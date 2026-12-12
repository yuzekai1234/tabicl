"""Retrieve complete agreement sets, including all ties at Hamming distance one.

Each column is mapped to its exact support-value rank or zero for an unseen
value. Prefix and suffix ranks form a collision-free key after deleting any
one coordinate. A fully matching row appears in all D sets. A one-coordinate
mismatch appears in exactly one. Thus a sum of D class histograms, corrected
for overcounting, gives counts inside radius one without pairwise distances.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ._anchor_calibration import _center
from ._axis_regions import column_scale_gain


# ---- A support-only dictionary with an explicit out-of-vocabulary code
def _ranks(bank: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    ordered, inverse = bank.contiguous().sort(dim=-1)
    positions = torch.arange(1, bank.size(-1) + 1, device=bank.device)
    marks = torch.ones_like(ordered, dtype=torch.bool)
    marks[..., 1:] = ordered[..., 1:] != ordered[..., :-1]
    code = (marks.long() * positions).cummax(dim=-1).values
    known = torch.empty_like(code).scatter_(-1, inverse, code)
    target = target.contiguous()
    left = torch.searchsorted(ordered, target)
    found = ordered.gather(-1, left.clamp_max(bank.size(-1) - 1)) == target
    return known, (left + 1) * found


def _chains(bank: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
    """For each position j, encode all earlier features and all later features."""
    n = bank.size(1)
    sentry = bank.new_ones(2, n), bank.new_ones(2, target.size(1))
    a, b = sentry
    pair, query = [a], [b]
    for i in range(bank.size(0) - 1):
        key = a * (n + 1) + torch.stack((bank[i], bank[-i - 1]))
        lookup = b * (n + 1) + torch.stack((target[i], target[-i - 1]))
        a, b = _ranks(key, lookup)
        pair.append(a)
        query.append(b)

    def combine(items: list[Tensor]) -> Tensor:
        prefix, suffix = torch.stack(items).unbind(1)
        return prefix * (n + 1) + suffix.flip(0)

    return combine(pair), combine(query)


def _tally(bank: Tensor, target: Tensor, labels: Tensor, classes: int) -> Tensor:
    """Count all exact matches to each dictionary, including entire boundary ties."""
    n = bank.size(1)
    cap = max(1, (1 << 23) // ((n + target.size(1)) * classes))
    result = torch.zeros(target.size(1), classes, device=bank.device, dtype=torch.long)
    for block, lookup in zip(bank.split(cap), target.split(cap)):
        known, queried = _ranks(block, lookup)
        counts = result.new_zeros(len(block), (n + 1) * classes, dtype=torch.int32)
        indices = known * classes + labels[None]
        counts.scatter_add_(1, indices, torch.ones_like(indices, dtype=counts.dtype))
        data = counts.view(len(block), n + 1, classes)
        rows = torch.arange(len(block), device=bank.device)[:, None]
        result += data[rows, queried].sum(0)
    return result


@torch.no_grad()
def agreement_counts(bank: Tensor, labels: Tensor, target: Tensor, classes: int) -> tuple[Tensor, Tensor]:
    """Compute exact and radius-one counts on the supplied coordinates.

    Parameters
    ----------
    bank, target : Tensor
        Finite preprocessed rows of the same width, in the same feature order.
        Only bank rows enter the dictionaries and class counts.
    labels : Tensor
        One native class label per bank row.
    classes : int
        Total native class count, including classes not observed in the bank.
    """
    if (bank.ndim != 2 or target.ndim != 2 or labels.shape != (len(bank),)
            or bank.size(1) != target.size(1) or min(*bank.shape, len(target)) < 1 or classes < 2
            or len(bank) >= 1 << 24):
        raise ValueError("Incompatible inputs for exact agreement")
    n, d = bank.shape
    # Repeated products are always compressed to 0..N before the next join.
    left, right = _ranks(bank.T, target.T)
    p, q = _chains(left, right)
    # In the last dictionary the excluded coordinate is the final one.
    full = (p[-1] // (n + 1)) * (n + 1) + left[-1]
    query = (q[-1] // (n + 1)) * (n + 1) + right[-1]
    exact = _tally(full[None], query[None], labels.long(), classes)
    nearby = _tally(p, q, labels.long(), classes) - (d - 1) * exact
    return exact.float(), nearby.float()


@torch.no_grad()
def agreement_features(
    bank: Tensor,
    labels: Tensor,
    query: Tensor,
    classes: int,
    seed: int,
    limit: int = 24,
    bins: int = 0,
    shuffle: bool = False,
) -> Tensor:
    """Compute three class-centered evidence scales from a disjoint omitted bank.

    Very wide tables use the most predictive columns measured in the bank.
    When bins are requested, agreement is defined on empirical quantile codes.
    """
    if limit < 1 or bins < 0 or bins == 1:
        raise ValueError("Invalid feature limit or quantile grid")
    if bank.size(1) > limit:
        gain, _ = column_scale_gain(bank, labels, classes, seed)
        cols = gain.topk(limit).indices
        bank, query = bank[:, cols], query[:, cols]
    if bins:
        values = bank.T.contiguous().sort().values
        ranks = torch.arange(1, bins, device=bank.device) * len(bank) // bins
        cuts = values[:, ranks].contiguous()
        bank = torch.searchsorted(cuts, bank.T.contiguous()).T
        query = torch.searchsorted(cuts, query.T.contiguous()).T
    if shuffle:
        gen = torch.Generator(device=bank.device).manual_seed(seed + 677)
        labels = labels[torch.randperm(len(labels), device=bank.device, generator=gen)]
    zero, one = agreement_counts(bank, labels, query, classes)
    terms = [_center((v + mass / classes).log()) for v, mass in ((zero, 1.), (zero, 16.), (one, 4.))]
    return torch.stack(terms, dim=-1)
