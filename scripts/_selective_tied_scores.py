"""Shared addresses in the scalar evidence used by the row-space write.

Use with study_selective_tied_scores.py. For a given key, subtract all K
votes at that key in a single local read. Do this for both supports and
external lookups. No row at a key can then be identified by its label
through differences in its own-address counts.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_tied_address import excluded
from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_distinct import DistinctIndex
from tabicl._model._anchor_equality import _fingerprint, equality_group
from tabicl._model._anchor_exclusion import _neighbors, exclude_labels
from tabicl._model._anchor_posterior import OmittedPrior


# ---- Address subtraction for a distinct-key distance index
@torch.no_grad()
def _lookup(index: DistinctIndex, x: Tensor) -> Tensor:
    book = index.book
    key = _fingerprint(x, book.coefficients)
    pos = torch.searchsorted(book.codes, key).clamp_max(len(book.order) - 1)
    source = book.order[pos]
    return torch.where((book.x[source] == x).all(1), index.tied.inverse[source], -1)


@torch.no_grad()
def _vote(
    full: Tensor, remainder: Tensor, own: Tensor, near: Tensor,
) -> Tensor:
    """Replace an own-key vote by its U version or drop and backfill the key."""
    keep = remainder[own.clamp_min(0)]
    mass = keep.sum(1, keepdim=True)
    corrected = keep / mass.clamp_min(1.)
    match = near == own[:, None]
    votes = torch.where(match[..., None], corrected[:, None], full[near])
    values = []
    for rank in (1, 4, 16, 64):
        count = votes[:, :rank].sum(1)
        if rank < near.size(1):
            replace = (mass == 0.) & match[:, :rank].any(1, keepdim=True)
            count = count + votes[:, rank] * replace
        values.append(_center((count + 1. / full.size(1)).log()))
    return torch.stack(values, dim=2)


@torch.no_grad()
def shared_terms(index: DistinctIndex, x: Tensor, y: Tensor) -> dict[str, Tensor]:
    """Rebuild only the exact and distance terms. x starts with all active rows."""
    k = len(y)
    if not 0 < k < len(index.book.x) or len(x) < k or y.shape != (k,):
        raise ValueError("Expected K ordered supports followed by zero or more queries")
    own = _lookup(index, x)
    tied = index.tied
    counts = (tied.full * tied.mass[:, None]).round()
    counts.index_add_(0, own[:k], -torch.nn.functional.one_hot(y.long(), counts.size(1)).float())
    exact = equality_group(counts[own.clamp_min(0)] * (own >= 0)[:, None], "label")
    pools = torch.cat([
        _vote(tied.full, counts, keys, _neighbors(index, query))
        for keys, query in zip(own.split(4096), x.split(4096))
    ])
    terms = {f"pool{r}": pools[..., j] for j, r in enumerate((1, 4, 16, 64))}
    terms.update(exact1=exact[..., 0], exact16=exact[..., 1])
    return terms


# ---- Keep all other readout inputs and the fitted coefficients identical
RULES = {
    "original": (), "prior": ("deep",), "window": ("pair",), "distance": ("pool",),
    "exact": ("exact",), "address": ("pool", "exact"), "votes": ("pool", "exact", "pair"),
    "shared": ("pool", "exact", "pair", "deep"),
}


@torch.no_grad()
def alternatives(prior: OmittedPrior, target: Tensor) -> Iterator[tuple[str, Tensor]]:
    """Intervene on one subset of the calibrated evidence at a time."""
    y, counts = prior.exclusion
    k, index = len(y), prior.index
    ids = torch.arange(len(index.book.x) - k, len(index.book.x), device=y.device)
    base = exclude_labels(index, ids, y, counts)
    query = prior._design(index, prior.offset, None, target[k:])
    base = {key: torch.cat((val, query[key])) for key, val in base.items()}
    if prior.tree is not None:
        base.update(prior.tree.terms(target))
    shared = shared_terms(index, target, y)
    masked = excluded(index.windows, target, y)[1]
    shared.update({f"pair{w}": masked[..., j] for j, w in enumerate((2, 8, 32, 128))})
    shared["deep"] = prior.offset.expand(len(target), -1)
    for rule, groups in RULES.items():
        trial = {key: shared[key] if key.startswith(groups) else value for key, value in base.items()}
        yield rule, prior.reader.apply(trial)
