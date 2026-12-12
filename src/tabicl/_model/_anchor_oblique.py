"""Support-only low-rank corrections to a diagonal multiscale retrieval metric.

Learn correlations between raw and marginal-rank features on the visible
support bank. A factor L augments the squared distance by ||(x-z)L||^2.
The resulting positive semidefinite metric still needs only one exact
search. No training-time autograd graph or backbone forward is required.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ._anchor_metric import MetricReader
from ._metric import _bandwidth, _distances
from ._routed_search import nearest_keys, score_cells


# ---- Analytic VJP of a smoothed NCA loss under a fixed local bandwidth
def _gradient(
    query: Tensor,
    bank: Tensor,
    same: Tensor,
    prior: Tensor,
    factor: Tensor,
    precision: Tensor,
    temperature: Tensor | None = None,
) -> Tensor:
    u, v = query @ factor, bank @ factor
    d = _distances(query, bank, precision)
    d += _distances(u, v, factor.new_ones(factor.size(1)))
    if temperature is None:
        temperature = _bandwidth(d)
    a = (-d / temperature).softmax(1)
    hit = (a * same).sum(1, keepdim=True)
    grad = a * (same - hit) / ((hit + .1 * prior[:, None]) * temperature)
    left = grad.sum(1, keepdim=True) * u - grad @ v
    right = grad.sum(0)[:, None] * v - grad.T @ u
    return 2. * (query.T @ left + bank.T @ right) / len(query)


@dataclass
class ObliqueKeys:
    """Learned projections that can be appended to the original neighbor keys."""

    projection: Tensor
    precision: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        reader: MetricReader,
        seed: int,
        rank: int = 16,
        steps: int = 24,
        energy: float = .5,
        shuffle: bool = False,
    ) -> ObliqueKeys:
        """Fit a trace-constrained metric correction, using only the outer visible bank."""
        if rank < 1 or steps < 0 or not 0 < energy <= 8:
            raise ValueError("Invalid projection configuration")
        metric = reader.metric
        x, labels = metric.bank, metric.labels
        n, d = x.shape
        if n < 64:
            raise ValueError("Need at least 64 visible supports")
        gen = torch.Generator(device=x.device).manual_seed(seed + 25093)
        r = min(rank, d)
        w = torch.randn(d, r, device=x.device, generator=gen) * (.12 / math.sqrt(r))
        if shuffle:
            alt = torch.Generator(device=x.device).manual_seed(seed + 25111)
            labels = labels[torch.randperm(n, generator=alt, device=x.device)]
        b = min(384, n // 4)
        m = min(n - b, 4096)
        first, second = torch.zeros_like(w), torch.zeros_like(w)
        for step in range(steps):
            perm = torch.randperm(n, generator=gen, device=x.device)
            q, s = perm[:b], perm[b:b + m]
            same = (labels[q, None] == labels[s]).float()
            prior = (same.sum(1) + 1.) / (m + metric.classes)
            grad = _gradient(x[q], x[s], same, prior, w, metric.precision)
            first.lerp_(grad, .1)
            second.lerp_(grad.square(), .001)
            scale = math.sqrt(1 - .999**(step + 1)) / (1 - .9**(step + 1))
            w.addcdiv_(first, second.sqrt() + 1e-8, value=-.12 * scale / math.sqrt(r))
            w.mul_((math.sqrt(d * energy) / w.norm().clamp_min(1e-8)).clamp_max(1.))
        precision = torch.cat((metric.precision, w.new_ones(r)))
        return cls(w, precision)

    @torch.no_grad()
    def lookup(self, reader: MetricReader, query: Tensor, probe: bool, strength: float = 1.) -> Tensor:
        """Scan one bank in bounded tiles after embedding raw and oblique coordinates."""
        if strength < 0 or not math.isfinite(strength):
            raise ValueError("Expected nonnegative finite metric energy")

        def project(x: Tensor) -> Tensor:
            return torch.cat((x, (x @ self.projection) * math.sqrt(strength)), 1)

        source = reader.metric.bank if probe else reader._transform(reader.x)
        bank, keys = project(source), project(reader._transform(query))
        near = nearest_keys(bank, keys, 64, score_cells(bank), precision=self.precision)
        return reader.visible[near] if probe else near
