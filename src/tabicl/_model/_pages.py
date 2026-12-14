"""Support-only partitions for amortizing local ICL over independently routed queries."""

from __future__ import annotations

from dataclasses import dataclass, replace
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

    def scores(self, keys: Tensor, query: Tensor, votes: int = 16) -> Tensor:
        """Return each context's share of the reciprocal ranks of nearby non-anchors."""
        count = min(votes, len(self.candidates))
        selected = keys[self.candidates]
        ids = cosine_neighbors(selected, query, count)
        with torch.autocast(device_type=query.device.type, enabled=False):
            dots = (F.normalize(query.float(), dim=-1)[:, None] * F.normalize(selected[ids].float(), dim=-1)).sum(-1)
            ordered = self.owner[ids.gather(1, dots.argsort(descending=True, stable=True))]
            weights = torch.arange(1, count + 1, device=keys.device).float().reciprocal()
            scores = weights.new_zeros(len(query), len(self.rows))
            scores.scatter_add_(1, ordered, weights.expand(len(query), -1))
        return scores / weights.sum()

    def route(self, keys: Tensor, query: Tensor, votes: int = 16) -> Tensor:
        """Route by a rank-weighted vote of nearby non-anchor rows, independently per query."""
        return self.scores(keys, query, votes).argmax(-1)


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


def read_mixture(
    predictor: ICLearning,
    memory: RowMemory,
    pages: Pages,
    keys: Tensor,
    batch_tokens: int,
    width: int,
    global_weight: float,
    seed: int,
    route_query: Tensor | None = None,
) -> Tensor:
    """Route a query to multiple contexts, evaluating each used support context once.

    At a boundary a single hard route can omit most of a query's nearest
    support. Read at most `width` pages and interpolate logits with local vote
    mass. Optionally include a global, independently sampled context, counting
    its full cost. No query provides keys or values for another query.
    """
    scores = pages.scores(keys, memory.query if route_query is None else route_query, votes=32)
    mass, route = scores.topk(min(width, scores.size(1)), sorted=False)
    weights = (1 - global_weight) * mass / mass.sum(dim=-1, keepdim=True)
    if global_weight:
        global_rows = stratified_indices(memory.labels, pages.rows.size(1), seed + 1)
        extra = route.new_full((len(route), 1), len(pages.rows))
        route = torch.cat((route, extra), dim=1)
        weights = torch.cat((weights, mass.new_full(extra.shape, global_weight)), dim=1)
        pages = replace(pages, rows=torch.cat((pages.rows, global_rows[None])))
    qid = torch.arange(len(route), device=route.device)[:, None].expand_as(route)
    active = weights > 0
    queries = replace(memory, query=memory.query[qid[active]])
    selected = read_pages(predictor, queries, pages, route[active], batch_tokens)
    result = selected.new_zeros(*route.shape, memory.n_classes)
    result[active] = selected
    return (weights[..., None] * result).sum(dim=1)


def batched_pages(
    predictor: ICLearning,
    support: Tensor,
    keys: Tensor,
    query: Tensor,
    labels: Tensor,
    k: int,
    seed: int,
    mixed: bool,
    blend: bool,
    batch_tokens: int = 32768,
) -> Tensor:
    """Pack pages from independent tables into one differentiable ICL pass.

    Offsets address disjoint spans. Routes and support sets have no gradients.
    Only gathered contexts enter the head, and each used context enters once.
    """
    batch, n, dim = support.shape
    q = query.size(1)
    row_ids, routes, weights = [], [], []
    offset = 0
    with torch.no_grad():
        for i in range(batch):
            pages = Pages.build(keys[i], labels[i], k, seed + i, k // 4 if mixed else 0)
            if blend:
                votes = pages.scores(keys[i], query[i], votes=32)
                mass, ids = votes.topk(min(2, len(pages.rows)), dim=-1, sorted=False)
                weights.append(mass / mass.sum(-1, keepdim=True))
            else:
                ids = pages.route(keys[i], query[i])[:, None]
                weights.append(torch.ones_like(ids, dtype=torch.float32))
            row_ids.append(pages.rows + i * n)
            routes.append(ids + offset)
            offset += len(pages.rows)
    rows = torch.cat(row_ids)
    route, weight = torch.cat(routes), torch.cat(weights)
    live = weight > 0
    qid = torch.arange(batch * q, device=route.device)[:, None].expand_as(route)
    combined = RowMemory(
        keys.reshape(-1, dim), support.reshape(-1, dim), query.reshape(-1, dim)[qid[live]],
        labels.flatten(), predictor.max_classes,
    )
    grouped = Pages(rows, rows.new_empty(0), rows.new_empty(0))
    logits = read_pages(predictor, combined, grouped, route[live], batch_tokens)
    padded = logits.new_zeros(*route.shape, predictor.max_classes)
    padded[live] = logits
    return (padded * weight[..., None]).sum(1).reshape(batch, q, -1)
