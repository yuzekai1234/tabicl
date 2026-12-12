"""Omitted-support class contrasts in a small empirical feature space.

Fit on U only. Each prediction on K, P or Q reads a shared collection of
coordinates. Histograms give additive main effects. Random conjunctions
augment the same space with interactions. A joint normal equation corrects
correlated marginal counts. No support rows are used as basis centers,
and no U-by-K affinity matrix or deep pass on U is needed.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_calibration import _center


# ---- A support-only, label-independent dictionary with fixed width
@dataclass
class OccupancyMap:
    """Threshold and conjunction dictionary shared between source, active rows and queries."""

    bins: int
    columns: Tensor
    cuts: Tensor
    pairs: Tensor
    bounds: Tensor

    @classmethod
    def fit(
        cls, x: Tensor, seed: int, bins: int, pairs: int, limit: int = 2048,
    ) -> OccupancyMap:
        """Keep binned main effects plus fixed random 2-D cut points."""
        if bins < 2 or pairs < 0 or limit < 2 or x.ndim != 2 or min(x.shape) < 1:
            raise ValueError("Invalid histogram setup")
        n, d = x.shape
        gen = torch.Generator(device=x.device).manual_seed(seed + 11203)
        bins = min(bins, max(2, limit // d))
        cols = torch.randperm(d, device=x.device, generator=gen)[:limit // bins]
        pairs = min(pairs, limit - len(cols) * bins) if len(cols) > 1 else 0
        values = x[:, cols].T.contiguous().sort().values
        levels = torch.arange(1, bins, device=x.device)
        cuts = values[:, (levels * n - 1) // bins]
        coord = torch.randint(0, len(cols), (2, pairs), device=x.device, generator=gen)
        coord[1] = (coord[0] + 1 + coord[1] % max(1, len(cols) - 1)) % len(cols)
        frac = torch.rand(2, pairs, device=x.device, generator=gen)
        rows = ((.05 + .90 * frac) * n).long().clamp_max(n - 1)
        return cls(bins, cols, cuts.contiguous(), cols[coord], values[coord, rows])

    @property
    def width(self) -> int:
        """The fixed cost of each sufficient statistic."""
        return self.bins * len(self.columns) + self.pairs.size(1)

    def tiles(self, x: Tensor) -> Iterator[tuple[slice, Tensor]]:
        """Emit equal-key occupancy indicators with bounded temporary space."""
        step = max(1, (1 << 23) // self.width)
        for start in range(0, len(x), step):
            ix = slice(start, start + step)
            values = x[ix, self.columns].T.contiguous()
            bins = torch.searchsorted(self.cuts, values)
            phi = x.new_zeros(len(x[ix]), self.width)
            phi[:, :len(self.columns) * self.bins].view(len(phi), -1, self.bins).scatter_(-1, bins.T[..., None], 1.)
            if self.pairs.size(1):
                test = (x[ix, self.pairs] <= self.bounds)
                # Centered signs include an interaction without favoring the low-low quadrant.
                phi[:, -self.pairs.size(1):] = (test[:, 0] == test[:, 1]).to(x.dtype)
            yield ix, phi


# ---- Solve main effects and conjunctions on the same excluded pool
@dataclass
class MomentMemory:
    """Ridge-shrunk class residuals from the omitted support measure."""

    basis: OccupancyMap
    center: Tensor
    weights: Tensor
    prior: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, y: Tensor, classes: int, seed: int, bins: int = 16, pairs: int = 512, shuffle: bool = False,
    ) -> MomentMemory:
        """Summarize U in a single Gram matrix and per-label occupancy counts."""
        if x.ndim != 2 or y.shape != (len(x),) or not 2 <= classes <= 10:
            raise ValueError("Expected a support matrix and 2 to 10 labels")
        x, y = x.float(), y.long()
        basis = OccupancyMap.fit(x, seed, bins, pairs)
        if shuffle:
            gen = torch.Generator(device=x.device).manual_seed(seed + 11309)
            y = y[torch.randperm(len(x), device=x.device, generator=gen)]
        target = F.one_hot(y, classes).float()
        observed = target.mean(0)
        prior = (target.sum(0) + 1.) / (len(y) + classes)
        gram = x.new_zeros(basis.width, basis.width)
        tally = x.new_zeros(basis.width, classes)
        for ix, z in basis.tiles(x):
            gram.addmm_(z.T, z)
            tally.addmm_(z.T, target[ix])
        mean = tally.sum(1) / len(x)
        centered = tally - (len(x) * mean)[:, None] * observed
        gram.addr_(mean, mean, alpha=-len(x))
        # Include an absolute floor in the penalty for rare cells and float32 roundoff.
        penalty = gram.diag().clamp_min(1) * .10 + 16.
        w = torch.linalg.solve_ex(gram + penalty.diag(), centered).result
        main = len(basis.columns) * basis.bins
        marginal = centered[:main] / (gram.diag()[:main, None].clamp_min(0.) + 16.)
        marginal = F.pad(marginal, (0, 0, 0, len(w) - main))
        additive = torch.linalg.solve_ex(
            gram[:main, :main] + penalty[:main].diag(), centered[:main],
        ).result
        additive = F.pad(additive, (0, 0, 0, len(w) - main))
        return cls(basis, mean, torch.stack((marginal, additive, w), -1), prior)

    @torch.no_grad()
    def retrieve(self, x: Tensor) -> Tensor:
        """Return marginal, additive and joint evidence for each row and class."""
        c = len(self.prior)
        if x.ndim != 2 or not len(x):
            raise ValueError("Expected a nonempty feature matrix")
        result = x.new_empty(len(x), c, 3, dtype=torch.float32)
        w = self.weights.flatten(1)
        for ix, z in self.basis.tiles(x.float()):
            values = ((z - self.center) @ w).reshape(-1, c, 3)
            # A first-order approximation to a class log probability contrast.
            values = (values / self.prior[None, :, None]).clamp(-12, 12)
            result[ix] = _center(values.transpose(1, 2)).transpose(1, 2)
        return result
