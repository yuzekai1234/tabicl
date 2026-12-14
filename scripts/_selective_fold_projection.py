"""Check whether to cross-fit the hidden-state projection as well as its labels.

Use with study_selective_fold_projection.py. For a fixed encoder output H,
an active half contains no score affected by one of its own labels. Using
only that half's scores in the projection blocks indirect feedback from the
other half. The native target-aware encoder always retains its own labels.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from tabicl._model._anchor_posterior import Pullback


# ---- Covariance can use H for every active row even if Z must stay local
RULES = (
    "common", "same", "mean", "cov", "covmean", "hybrid", "cross", "unmatched", "random",
)


@torch.no_grad()
def _project(h: Tensor, z: Tensor, ids: Tensor, shared_cov: bool) -> Pullback:
    if not shared_cov:
        return Pullback.fit(h[ids], z[ids])
    # Pad the missing cross-moments with zeros, then scale by inverse coverage.
    # The full H covariance stays fixed. The only observed Z rows are local.
    target = torch.zeros_like(z)
    offset = z[ids].mean(0)
    target[ids] = (z[ids] - offset) * (len(h) / len(ids))
    model = Pullback.fit(h, target)
    model.offset = offset
    return model


@torch.no_grad()
def writes(h: Tensor, scores: Tensor, k: int, seed: int) -> Iterator[tuple[str, Tensor]]:
    """Write within each active half; Q may use the global or averaged local projection."""
    if h.ndim != 3 or h.shape[:2] != (1, len(scores)) or not 4 <= k < len(scores):
        raise ValueError("Expected one split K plus queries")
    x = h[0].float()
    shared = Pullback.fit(x[:k], scores[:k])
    base = .5 * shared.message(x, scores)
    yield "common", base[None]
    rng = torch.Generator(device=x.device)
    for matched, cov in ((True, False), (True, True), (False, False)):
        rng.manual_seed(seed + (143 if matched else 384))
        halves = torch.randperm(k, generator=rng, device=x.device).tensor_split(2)
        same, opposite, mean = base.clone(), base.clone(), torch.zeros_like(base[k:])
        for group, other in (halves, tuple(reversed(halves))):
            projection = _project(x[:k], scores[:k], group, cov)
            same[group] = .5 * projection.message(x[group], scores[group])
            opposite[other] = .5 * projection.message(x[other], scores[other])
            mean += .25 * projection.message(x[k:], scores[k:])
        paired = torch.cat((same[:k], mean))
        if matched and not cov:
            yield "same", same[None]
            yield "mean", paired[None]
            yield "hybrid", .5 * (base + same)[None]
            yield "cross", opposite[None]
        elif matched:
            yield "cov", same[None]
            yield "covmean", paired[None]
        else:
            yield "unmatched", same[None]
            yield "random", paired[None]
