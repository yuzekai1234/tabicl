"""Fit transformations and neighbor precision on visible rows, then read the entire bank.

The order lookup uses an empirical CDF from supports. For limited-cardinality
features a separate option discards the arbitrary distance between category
codes and uses exact membership channels. The map is fixed before any probes
or prediction queries arrive.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ._metric import MetricMemory
from ._rank_memory import _rank
from ._routed_search import nearest_keys, score_cells


# ---- Independent transformations for distance fitting
MAPS = ("linear", "ranks", "normal", "hybrid", "indicator", "mixed")


@dataclass
class SupportMap:
    """Support-fitted marginal ranks or tests for exact memberships."""

    mode: str
    ordered: Tensor | None = None
    features: Tensor | None = None
    markers: Tensor | None = None
    numeric: Tensor | None = None

    def tensors(self) -> list[Tensor]:
        """All retained rank dictionaries and membership coordinates."""
        return [v for v in vars(self).values() if isinstance(v, Tensor)]

    @classmethod
    @torch.no_grad()
    def fit(cls, x: Tensor, mode: str, limit: int = 16) -> SupportMap:
        """Use at most limit equality keys per discrete coordinate."""
        if x.ndim != 2 or min(x.shape) < 1 or mode not in MAPS or limit < 3:
            raise ValueError("Invalid support representation")
        if mode == "linear":
            return cls(mode)
        ordered = x.T.contiguous().sort().values
        if mode not in ("indicator", "mixed"):
            return cls(mode, ordered)
        first = torch.nn.functional.pad(ordered[:, 1:] != ordered[:, :-1], (1, 0), value=True)
        size = first.sum(1)
        take = (size > 2) & (size <= limit)
        numeric = torch.nonzero(~take).flatten()
        new = torch.nonzero(first & take[:, None])
        if len(new) > 512:
            # Cap entire coordinates rather than splitting a categorical domain.
            keep = (size * take).cumsum(0) <= 512
            take &= keep
            numeric = torch.nonzero(~take).flatten()
            new = torch.nonzero(first & take[:, None])
        columns = new[:, 0].contiguous()
        markers = ordered[columns, new[:, 1]]
        coords = ordered[numeric] if mode == "mixed" else None
        return cls(mode, coords, columns, markers, numeric)

    def apply(self, x: Tensor) -> Tensor:
        """Return independent keys for any number of rows, never fitted to query ranks."""
        if self.mode == "linear":
            return x
        if self.features is not None:
            tests = (x[:, self.features] == self.markers).float()
            chosen = x[:, self.numeric]
            if self.ordered is None or not chosen.size(1):
                return torch.cat((chosen, tests), 1)
            return torch.cat((_rank(self.ordered, chosen), tests), 1)
        rank = _rank(self.ordered, x)
        if self.mode == "normal":
            return torch.erfinv((rank / 3**.5).clamp(-.9999, .9999)) * 2**.5
        if self.mode == "hybrid":
            return torch.cat((x, rank), 1)
        return rank


@dataclass
class MetricReader:
    """A metric fitted once, before adding probe labels to the final training bank."""

    mapping: SupportMap
    metric: MetricMemory
    visible: Tensor
    x: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, y: Tensor, classes: int, visible: Tensor, seed: int, mode: str, steps: int,
    ) -> MetricReader:
        """Fit only on data outside the outer calibration fold."""
        source = x[visible]
        transform = SupportMap.fit(source, mode)
        memory = MetricMemory.fit(transform.apply(source), y[visible], classes, seed, steps=steps)
        return cls(transform, memory, visible, x)

    def _transform(self, x: Tensor) -> Tensor:
        z = self.mapping.apply(x)
        return ((z.float() - self.metric.mean) / self.metric.scale).clamp(-6, 6)

    @torch.no_grad()
    def lookup(self, query: Tensor, probe: bool) -> Tensor:
        """Find 64 individual neighbors in bounded tiles without reading probe labels."""
        bank = self.metric.bank if probe else self._transform(self.x)
        rows = nearest_keys(bank, self._transform(query), 64, score_cells(bank), precision=self.metric.precision)
        return self.visible[rows] if probe else rows
