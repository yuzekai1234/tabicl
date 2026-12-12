"""Estimate a diagonal retrieval metric from disjoint support neighborhoods.

The stochastic target is negative log probability of a held-out support label
under a soft neighbor classifier. This is related to NCA, with minibatches,
smoothed probabilities and a local bandwidth. It is a supervised per-table
fit, not an update to TabICL. Final retrieval covers every support row.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import zlib

import torch
from torch import Tensor

from ._evidence import VoteIndex, Votes, _votes


# ---- Diagonal metric objective
def _distances(query: Tensor, bank: Tensor, weights: Tensor) -> Tensor:
    """B by M pairwise squared distances, without a B by M by D tensor."""
    weighted = query * weights
    q_norm = (weighted * query).sum(1, keepdim=True)
    k_norm = bank.square() @ weights
    return torch.addmm(q_norm + k_norm, weighted, bank.T, alpha=-2)


def _bandwidth(distances: Tensor) -> Tensor:
    """Set a detached temperature using the nearest 32 rows of each support probe."""
    size = min(distances.size(1), 32)
    local = distances.topk(size, largest=False).values
    spread = local[:, -1:] - local[:, :1]
    return spread.clamp_min(1e-3) / math.log(max(2, size))


def _metric_grad(
    query: Tensor,
    bank: Tensor,
    weights: Tensor,
    same: Tensor,
    prior: Tensor,
    temperature: Tensor | None = None,
) -> Tensor:
    """Return the partial derivative w.r.t. unnormalized log precisions.

    Hold the local bandwidth fixed within an update. Label smoothing caps
    the influence of a query with no eligible near neighbor of its class.
    """
    distances = _distances(query, bank, weights)
    if temperature is None:
        temperature = _bandwidth(distances)
    attention = (-distances / temperature).softmax(1)
    hit = (attention * same).sum(1, keepdim=True)
    deriv = attention * (same - hit) / ((hit + 0.1 * prior[:, None]) * temperature)
    # Compute sum_{i,j} deriv_ij * (x_i - x_j)^2 separately for each column.
    grad = deriv.sum(0) @ bank.square() + deriv.sum(1) @ query.square()
    grad = grad - 2 * ((deriv @ bank) * query).sum(0)
    return weights * grad / len(query)


@torch.no_grad()
def _precisions(z: Tensor, labels: Tensor, classes: int, seed: int, steps: int) -> Tensor:
    """Estimate bounded, regularized feature scales from support-only minibatches."""
    n, d = z.shape
    if steps < 0:
        raise ValueError("Expected a nonnegative number of metric updates")
    if n < 64 or steps == 0:
        return z.new_ones(d)
    gen = torch.Generator(device=z.device).manual_seed(seed)
    b = min(384, n // 4)
    m = min(n - b, 4096)
    logits = z.new_zeros(d)
    first, second = torch.zeros_like(logits), torch.zeros_like(logits)
    for i in range(steps):
        perm = torch.randperm(n, generator=gen, device=z.device)
        q, s = perm[:b], perm[b:b + m]
        same = (labels[q, None] == labels[s]).float()
        # Smooth with a support-only class prior, excluding the probes.
        prior = (same.sum(1) + 1) / (m + classes)
        grad = _metric_grad(z[q], z[s], logits.exp(), same, prior)
        grad = grad + (0.01 / d) * logits
        first.lerp_(grad, 0.1)
        second.lerp_(grad.square(), 0.001)
        scale = math.sqrt(1 - 0.999**(i + 1)) / (1 - 0.9**(i + 1))
        logits.addcdiv_(first, second.sqrt() + 1e-7, value=-0.22 * scale)
        logits.sub_(logits.mean()).clamp_(-4, 4)
    return 0.05 + 0.95 * logits.softmax(0) * d


# ---- All-row lookup
@dataclass
class MetricMemory:
    """Support feature keys with an optional table-fitted diagonal metric."""

    bank: Tensor
    labels: Tensor
    classes: int
    mean: Tensor
    scale: Tensor
    precision: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, y: Tensor, classes: int, seed: int, steps: int = 16) -> MetricMemory:
        """Fit the index without any production queries, their labels or model outputs."""
        if x.ndim != 2 or not x.size(1) or y.shape != (len(x),) or not len(y) or classes < 2:
            raise ValueError("Expected a nonempty support table and class labels")
        with torch.autocast(x.device.type, enabled=False):
            scale, mean = torch.std_mean(x.float(), dim=0, correction=0)
            scale = scale.clamp_min(1e-5)
            z = ((x.float() - mean) / scale).clamp(-6, 6)
            precision = _precisions(z, y.long(), classes, seed, steps)
            return cls(z, y.long(), classes, mean, scale, precision)

    @torch.no_grad()
    def lookup(self, x: Tensor) -> Votes:
        """Evaluate the same multiscale posterior and smoothing as the angular control."""
        with torch.autocast(x.device.type, enabled=False):
            z = ((x.float() - self.mean) / self.scale).clamp(-6, 6)
            result = []
            size = max(1, min(8192, (1 << 22) // len(self.labels)))
            weighted = self.bank * self.precision
            norm = (weighted * self.bank).sum(1)
            for query in z.split(size):
                score = torch.addmm(-norm, query, weighted.T, alpha=2)
                result.append(_votes(score, self.labels, self.classes, (1, 4, 16, 64)))
            return Votes(torch.cat(result), None)


def fit_index(
    x: Tensor,
    y: Tensor,
    classes: int,
    metric: str,
    seed: int,
    view: int,
) -> VoteIndex | MetricMemory:
    """Build a view-specific index, matching the research evaluator's varying view seed."""
    if metric == "angular":
        return VoteIndex.fit(x, y, classes)
    if metric not in ("l2", "nca"):
        raise ValueError("Unknown local evidence metric")
    view_seed = zlib.crc32(f"{seed}|{view + 1}".encode()) % (2**31)
    return MetricMemory.fit(x, y, classes, view_seed, steps=16 if metric == "nca" else 0)
