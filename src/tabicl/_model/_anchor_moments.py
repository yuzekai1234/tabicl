"""Encode omitted rows with additive and random-interaction moment summaries.

Every row of the disjoint bank contributes to a regularized normal equation.
The code size is bounded independently of K. There is no matrix of omitted
versus active rows. A fitted dictionary is applied in the same way to K real
supports, calibration queries and later requests.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_calibration import _center
from ._axis_regions import column_scale_gain


# ---- Support-only nonlinear basis
BASES = ("bins", "pairs", "oblique")


@dataclass
class RankBasis:
    """Fixed rank cut points and optional additive or nonlinear interactions."""

    columns: Tensor
    edges: Tensor
    directions: Tensor
    offsets: Tensor
    bins: int
    kind: str

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, y: Tensor, classes: int, seed: int, kind: str, width: int, bins: int,
    ) -> RankBasis:
        """Fit quantile cells using at most 256 support coordinates."""
        if (kind not in BASES or x.ndim != 2 or y.shape != (len(x),) or min(x.shape) < 1 or classes < 2
                or bins < 2 or width < bins or width > 4096):
            raise ValueError("Invalid rank basis")
        gen = torch.Generator(device=x.device).manual_seed(seed + 829)
        limit = max(1, width // bins) if kind == "bins" else min(256, width)
        if limit >= x.size(1):
            cols = torch.arange(x.size(1), device=x.device)
        else:
            gain = column_scale_gain(x, y, classes, seed)[0]
            cols = gain.topk(limit).indices
        order = x[:, cols].T.contiguous().sort().values
        ranks = (torch.arange(1, bins, device=x.device) * len(x) // bins).clamp_min_(1)
        # Use a midpoint wherever the cut is strictly inside a gap.
        low, high = order[:, ranks - 1], order[:, ranks.clamp_max(len(x) - 1)]
        edges = ((low + high) * .5).contiguous()
        if kind == "pairs":
            # Concatenate two threshold bits to form four exclusive outcomes.
            pairs = width // 4
            if pairs < 1:
                raise ValueError("At least one pair is required")
            proj = torch.randint(len(cols), (2, pairs), generator=gen, device=x.device)
            delta = torch.randint(1, max(2, len(cols)), (pairs,), generator=gen, device=x.device)
            proj[1] = (proj[0] + delta) % len(cols)
            bias = torch.randint(bins - 1, (2, pairs), generator=gen, device=x.device)
        elif kind == "oblique":
            proj = torch.randn(len(cols), width, generator=gen, device=x.device) / len(cols)**.5
            bias = torch.rand(width, device=x.device, generator=gen) * 2. - 1.
        else:
            proj, bias = x.new_empty(0), x.new_empty(0)
        return cls(cols, edges, proj, bias, bins, kind)

    def encode(self, x: Tensor) -> Tensor:
        """Do not use any batch statistics of x."""
        values = x[:, self.columns].T.contiguous()
        cells = torch.searchsorted(self.edges, values).T
        width = self.bins
        if self.kind == "oblique":
            ranks = (cells.float() + .5) * (2. / width) - 1.
            return F.relu(ranks @ self.directions + self.offsets)
        if self.kind == "pairs":
            flags = cells[:, self.directions] > self.offsets
            cells = flags[:, 0].long() * 2 + flags[:, 1]
            width = 4
        out = x.new_zeros((len(x), cells.size(1), width))
        return out.scatter_(2, cells[:, :, None], 1.).flatten(1)


# ---- Bounded moment fit and regularization path
@dataclass
class MomentMemory:
    """Store per-class projections at three levels of regularization."""

    basis: RankBasis
    mean: Tensor
    prior: Tensor
    weights: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, y: Tensor, classes: int, seed: int, kind: str, width: int = 384, bins: int = 12,
        shuffle: bool = False, chunk: int = 16384,
    ) -> MomentMemory:
        """Fit one empirical covariance, three ridge solutions, no neural updates."""
        if chunk < 1:
            raise ValueError("Positive tile size required")
        if shuffle:
            gen = torch.Generator(device=x.device).manual_seed(seed + 677)
            y = y[torch.randperm(len(y), generator=gen, device=x.device)]
        basis = RankBasis.fit(x, y, classes, seed, kind, width, bins)
        n = len(y)
        p = basis.encode(x[:1]).size(1)
        target = F.one_hot(y.long(), classes).float()
        prior = target.mean(0)
        gram, cross, mean = x.new_zeros(p, p), x.new_zeros(p, classes), x.new_zeros(p)
        for j in range(0, n, chunk):
            block = basis.encode(x[j:j + chunk])
            gram.addmm_(block.T, block)
            cross.addmm_(block.T, target[j:j + chunk] - prior)
            mean += block.sum(0)
        mean /= n
        gram = gram / n - mean[:, None] * mean[None]
        # The trace determines a unit for comparing sparse and dense feature maps.
        floor = gram.diagonal().mean().clamp_min(.01)
        strengths = (floor * x.new_tensor([.04, .4, 4.])).clamp_min(1e-4)
        eye = torch.eye(p, device=x.device)
        systems = gram[None] + strengths[:, None, None] * eye
        weights = torch.linalg.solve_ex(systems, (cross / n)[None]).result
        weights = weights.permute(1, 2, 0).reshape(p, classes * len(strengths))
        return cls(basis, mean, prior, weights)

    @torch.no_grad()
    def retrieve(self, query: Tensor) -> Tensor:
        """Return class-centered logs of stabilized probabilities, shaped rows by classes by scales."""
        parts = []
        for x in query.split(16384):
            score = (self.basis.encode(x) - self.mean) @ self.weights
            score = score.view(len(x), len(self.prior), 3) + self.prior[None, :, None]
            prob = score.clamp_min(.0) + .025 * self.prior[None, :, None] + .005 / len(self.prior)
            parts.append(_center(prob.log().transpose(1, 2)).transpose(1, 2))
        return torch.cat(parts)
