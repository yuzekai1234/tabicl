"""Support-only partitions for amortizing local ICL over independently routed queries."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .learning import ICLearning
from ._selective import RowMemory, cosine_neighbors, read_context, stratified_indices


# ---- Construct balanced neighborhoods using support keys only
def _bisect(keys: Tensor, depth: int, seed: int) -> Tensor:
    """Recursively split at the median projection, refining the directions with power iteration.

    Ragged nodes differ by at most one row. Use a shared padded layout for
    vectorized power iterations without introducing a quadratic distance matrix.
    """
    n, d = keys.shape
    ids = torch.arange(n, device=keys.device)
    gen = torch.Generator(device=keys.device).manual_seed(seed)
    for level in range(depth):
        groups = 2**level
        width = math.ceil(n / groups)
        cuts = torch.arange(groups + 1, device=ids.device) * n // groups
        pos = cuts[:-1, None] + torch.arange(width, device=ids.device)
        mask = pos < cuts[1:, None]
        x = keys[ids[pos.clamp_max(n - 1)]]
        center = (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        x = (x - center[:, None]) * mask[..., None]
        direction = torch.randn(groups, d, 1, generator=gen, device=x.device)
        for _ in range(4):
            direction = F.normalize(x.transpose(1, 2) @ (x @ direction), dim=1)
        scores = (x @ direction).squeeze(-1).masked_fill(~mask, torch.inf)
        ranks = scores.argsort(stable=True)
        # Valid positions within each sorted node are always a prefix.
        ids = ids[pos.gather(1, ranks)[mask]]
    return ids


@dataclass
class Pages:
    """Shared contexts and a row-to-page routing map for one table view."""

    rows: Tensor
    candidates: Tensor
    owner: Tensor

    @classmethod
    def build(
        cls,
        keys: Tensor,
        labels: Tensor,
        k: int,
        seed: int,
        global_size: int,
    ) -> Pages:
        """Place all non-anchors on a primary page; adjacent pages can overlap."""
        n = len(keys)
        if not 0 <= global_size < k <= n:
            raise ValueError("Require 0 <= global_size < K <= N")
        device = keys.device
        local = k - global_size
        anchors = stratified_indices(labels, global_size, seed) if global_size else labels.new_empty(0)
        available = torch.ones(n, device=device, dtype=torch.bool)
        available[anchors] = False
        candidates = torch.arange(n, device=device)[available]
        size = n - global_size
        count = math.ceil(size / local)
        with torch.autocast(device_type=device.type, enabled=False):
            order = _bisect(F.normalize(keys[candidates].float(), dim=-1), math.ceil(math.log2(count)), seed)
        candidates = candidates[order]
        cut = torch.arange(count + 1, device=device) * size // count
        starts = ((cut[:-1] + cut[1:] - local) // 2).clamp(0, size - local)
        rows = candidates[starts[:, None] + torch.arange(local, device=device)]
        owners = torch.bucketize(torch.arange(size, device=device), cut[1:-1], right=True)
        return cls(torch.cat((rows, anchors.expand(count, -1)), dim=1), candidates, owners)

    def route(self, keys: Tensor, query: Tensor, votes: int = 16) -> Tensor:
        """Route by a rank-weighted vote of nearby non-anchor rows, independently per query."""
        count = min(votes, len(self.candidates))
        selected = keys[self.candidates]
        ids = cosine_neighbors(selected, query, count)
        with torch.autocast(device_type=query.device.type, enabled=False):
            dots = (F.normalize(query.float(), dim=-1)[:, None] * F.normalize(selected[ids].float(), dim=-1)).sum(-1)
            ordered = self.owner[ids.gather(1, dots.argsort(descending=True, stable=True))]
            weights = torch.arange(1, count + 1, device=keys.device).float().reciprocal()
            scores = weights.new_zeros(len(query), len(self.rows))
            scores.scatter_add_(1, ordered, weights.expand(len(query), -1))
        return scores.argmax(-1)


# ---- Execute a used page once, with queries grouped only for batching
def read_pages(
    predictor: ICLearning, memory: RowMemory, pages: Pages, route: Tensor, batch_tokens: int
) -> Tensor:
    """Group equal-length contexts without allowing any query to act as a key."""
    page_ids, counts = route.unique(sorted=True, return_counts=True)
    # Group similarly occupied pages to limit padding. No interaction across the batch dimension.
    order = counts.argsort()
    counts = counts[order]
    page_ids = page_ids[order]
    offsets = torch.bincount(route, minlength=len(pages.rows)).cumsum(0)[page_ids] - counts
    indices = route.argsort(stable=True)
    result = memory.query.new_empty(len(route), memory.n_classes, dtype=torch.float32)
    k = pages.rows.size(1)
    sizes = counts.tolist()
    end = len(sizes)
    while end:
        qmax = sizes[end - 1]
        start = max(0, end - max(1, batch_tokens // (k + qmax)))
        selected = pages.rows[page_ids[start:end]]
        col = torch.arange(qmax, device=route.device)
        keep = col < counts[start:end, None]
        ix = indices[(offsets[start:end, None] + col).clamp_max(len(indices) - 1)]
        logits = read_context(predictor, memory.support[selected], memory.query[ix], memory.n_classes)
        result[ix[keep]] = logits[keep]
        end = start
    return result
