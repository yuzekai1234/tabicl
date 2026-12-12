"""Route omitted support rows to K genuine anchors with bounded candidate sets.

Rows are sorted under several random hyperplane hashes. An omitted row can
vote for a few anchors around its insertion points. There is no all-pairs
distance matrix, no production-query input and no trainable router. Routing
cost is O(R N log N + N R W d) at fixed hash length and search dimension d.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from ._transport import _gather


# ---- Bounded search
def _complement(ids: Tensor, n: int) -> Tensor:
    """Return the support positions outside the active set, in input order."""
    b, k = ids.shape
    # A permutation trick avoids a device-host synchronization per microbatch.
    numbers = torch.arange(n, device=ids.device).expand(b, -1)
    marked = numbers.scatter(1, ids, n)
    return marked.sort(1).values[:, :n - k]


def _space(x: Tensor, generator: torch.Generator, limit: int) -> Tensor:
    """Whiten coordinates using supports only, then cap the dimension for routing."""
    sd, mean = torch.std_mean(x.float(), dim=1, correction=0, keepdim=True)
    z = ((x.float() - mean) / sd.clamp_min(1e-5)).clamp_(-6, 6)
    if x.size(2) > limit:
        projection = torch.randn(x.size(2), limit, generator=generator, device=x.device) / math.sqrt(limit)
        z = z @ projection
    return z


def _codes(x: Tensor, generator: torch.Generator, rounds: int) -> Tensor:
    """Give nearby directions long matching hash prefixes. Randomize exact ties."""
    b, n, d = x.shape
    bits = 16
    planes = torch.randn(d, rounds * bits, generator=generator, device=x.device)
    projections = x @ planes
    code = (projections > 0).reshape(b, n, rounds, bits).float()
    weights = torch.arange(bits, device=x.device, dtype=torch.float32).exp2()
    values = code @ weights
    noise = torch.rand(values.shape, device=x.device, generator=generator)
    return (values + noise).transpose(1, 2).contiguous()


def _candidates(sorted_codes: Tensor, order: Tensor, probes: Tensor, width: int) -> Tensor:
    """Map each query to at most rounds * width local indices."""
    k = sorted_codes.size(-1)
    width = min(k, width)
    start = (torch.searchsorted(sorted_codes, probes.contiguous()) - width // 2).clamp(0, k - width)
    positions = start[..., None] + torch.arange(width, device=order.device)
    found = order.gather(2, positions.flatten(2)).view(*positions.shape)
    return found.transpose(1, 2).flatten(2)


@dataclass
class Assignment:
    """Nonnegative outgoing mass per omitted row, directed to real anchor positions."""

    omitted: Tensor
    destinations: Tensor
    weights: Tensor
    k: int

    def shuffle(self, seed: int) -> Assignment:
        """Break feature matching, exactly preserving every anchor's incoming mass."""
        gen = torch.Generator(device=self.omitted.device).manual_seed(seed)
        random_keys = torch.rand(self.omitted.shape, generator=gen, device=self.omitted.device)
        sources = self.omitted.gather(1, random_keys.argsort(1))
        return Assignment(sources, self.destinations, self.weights, self.k)

    def reduce(self, features: Tensor) -> Tensor:
        """Scatter each omitted vector at most fanout times without materializing an N by K tensor."""
        raw = _gather(features.float(), self.omitted)
        out = raw.new_zeros(len(features), self.k, features.size(2))
        for indices, weight in zip(self.destinations.unbind(-1), self.weights.unbind(-1)):
            out.scatter_add_(1, indices.unsqueeze(-1).expand_as(raw), weight.unsqueeze(-1) * raw)
        return out

    def counts(self) -> Tensor:
        """Return represented mass, including one unit for each anchor itself."""
        out = self.weights.new_ones(len(self.weights), self.k)
        return out.scatter_add_(1, self.destinations.flatten(1), self.weights.flatten(1))


@torch.no_grad()
def assign_omitted(
    features: Tensor,
    ids: Tensor,
    seed: int,
    rounds: int = 4,
    width: int = 8,
    fanout: int = 2,
    limit: int = 64,
) -> Assignment:
    """Build a sparse assignment using only support features and chosen row IDs.

    Parameters
    ----------
    features : Tensor of shape (B, N, D)
        Preprocessed features or frozen support embeddings.
    ids : Tensor of shape (B, K)
        Unique support indices. The order defines the destination numbering.
    seed : int
        Seed for projection, hash planes and tie resolution.
    rounds, width : int
        Number of hash orders and maximum candidates per order.
    fanout : int
        Maximum destinations per omitted sample, at most width.
    limit : int
        Bound on feature dimension for computing approximate distances.
    """
    if (features.ndim != 3 or ids.ndim != 2 or len(features) != len(ids) or not 1 <= ids.size(1) <= features.size(1)
            or min(rounds, width, limit, fanout, features.size(2)) < 1 or fanout > width):
        raise ValueError("Expected compatible supports and a feasible candidate budget")
    b, n, _ = features.shape
    k = ids.size(1)
    other = _complement(ids, n)
    if k == n:
        empty = other.unsqueeze(-1)
        return Assignment(other, empty, empty.float(), k)
    with torch.autocast(features.device.type, enabled=False):
        gen = torch.Generator(device=features.device).manual_seed(seed)
        z = _space(features, gen, limit)
        codes = _codes(z, gen, rounds)
        anchors = _gather(z, ids)
        lookup = codes.gather(2, ids[:, None, :].expand(-1, rounds, -1))
        ordered, order = lookup.sort(dim=2)
        distance_budget = max(1, (1 << 23) // (b * rounds * width * z.size(2)))
        dest, weights = [], []
        for row in other.split(distance_budget, dim=1):
            probe = codes.gather(2, row[:, None].expand(-1, rounds, -1))
            candidates = _candidates(ordered, order, probe, width).sort(-1).values
            values = _gather(anchors, candidates.flatten(1)).view(*candidates.shape, -1)
            distances = (values - _gather(z, row).unsqueeze(2)).square().sum(-1)
            # Multiple hash hits must not multiply the vote to one anchor.
            distances[:, :, 1:].masked_fill_(candidates[:, :, 1:] == candidates[:, :, :-1], torch.inf)
            nearest, pos = distances.topk(min(k, fanout), largest=False)
            dest.append(candidates.gather(2, pos))
            # A distant anchor should get little mass when a near-duplicate is available.
            evidence = (nearest + 1e-4 * z.size(2)).reciprocal().square()
            weights.append(evidence / evidence.sum(2, keepdim=True))
        return Assignment(other, torch.cat(dest, dim=1), torch.cat(weights, dim=1), k)


# ---- Input moments
@dataclass
class AnchorMoments:
    """Support-only moments, with a real row and its original label as the base."""

    active: Tensor
    features: Tensor
    label_mean: Tensor
    scalars: Tensor
    counts: Tensor

    @classmethod
    def build(
        cls,
        keys: Tensor,
        labels: Tensor,
        label_vectors: Tensor,
        ids: Tensor,
        edges: Assignment,
        classes: int,
    ) -> AnchorMoments:
        """Pool omitted features and labels into deviations from real support vectors.

        All class-indexed inputs enter through supervised label embeddings
        or scalar statistics that do not depend on class ordering.
        """
        if (keys.shape != label_vectors.shape or labels.shape != keys.shape[:2]
                or ids.shape != (len(keys), edges.k) or classes < 2):
            raise ValueError("Expected matched feature and label vectors")
        b, n, d = keys.shape
        with torch.autocast(keys.device.type, enabled=False):
            anchors = _gather(keys, ids)
            active = anchors + _gather(label_vectors, ids)
            y = labels.long()
            label = y.gather(1, ids)
            onehot = F.one_hot(y, classes).float()
            count = edges.counts()
            share = 1 - count.reciprocal()
            features = edges.reduce(keys) / count[..., None] - share[..., None] * anchors.float()
            observed = _gather(label_vectors, ids).float()
            change = edges.reduce(label_vectors) / count[..., None] - share[..., None] * observed
            frequency = (edges.reduce(onehot) + _gather(onehot, ids)) / count[..., None]
            same = frequency.gather(2, label[..., None]).squeeze(2)
            concentration = frequency.square().sum(2)
            prior = (onehot.sum(1) + 1.) / (n + classes)
            surprise = -prior.gather(1, label).log()
            dispersion = features.square().mean(2) / anchors.float().square().mean(2).clamp_min(1e-6)
            ratio = math.log(n / ids.size(1))
            info = torch.stack((
                count.log(), count.log() - ratio, share, same, concentration, surprise,
                dispersion.sqrt(), count.new_full(count.shape, ratio),
            ), dim=-1)
        return cls(active, features, change, info, count)

    def blend(self, features: float, labels: float) -> Tensor:
        """Nonlearned feature and label shrinkage, in the input representation space."""
        moved = features * self.features + labels * self.label_mean
        return self.active + moved.to(self.active.dtype)
