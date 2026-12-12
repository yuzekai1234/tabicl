"""Use errors of the same held-out probe rows already charged to deep ICL.

A probe is never a deep key. Its observed minus predicted class frequencies
can influence other probes in the shallow readout, with self matches removed.
Distances may use the query-side hidden state of the compressed backbone.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

from ._anchor_calibration import _center
from ._routed_search import nearest_keys, score_cells


@dataclass
class ProbeMemory:
    """Feature keys, observed labels and predictions from K deep supports."""

    keys: Tensor
    center: Tensor
    y: Tensor
    probability: Tensor
    unit: bool

    @classmethod
    @torch.no_grad()
    def build(cls, features: Tensor, logits: Tensor, y: Tensor, unit: bool = True) -> ProbeMemory:
        """Build only from rows which were queries to the same frozen context."""
        if (features.ndim != 2 or logits.ndim != 2 or y.shape != (len(features),)
                or len(features) != len(logits) or len(y) < 2 or logits.size(1) < 2):
            raise ValueError("Expected query keys and one labeled prediction for each probe")
        center = features.float().mean(0)
        keys = features.float() - center
        if unit:
            keys = F.normalize(keys, dim=-1)
        return cls(keys, center, y.long(), logits.float().softmax(-1), unit)

    @torch.no_grad()
    def _signals(self, rows: Tensor, name: str, scales: tuple[int, ...]) -> dict[str, Tensor]:
        c = self.probability.size(1)
        expected = self.probability.new_zeros(len(rows), c)
        observed = torch.zeros_like(expected)
        out = {}
        last = 0
        for size in scales:
            nbr = rows[:, last:size]
            labels = self.y[nbr]
            observed.scatter_add_(1, labels, torch.ones_like(nbr, dtype=torch.float))
            expected += self.probability[nbr].sum(1)
            out[f"{name}vote{size}"] = _center((observed + 1. / c).log())
            out[f"{name}res{size}"] = _center((observed + 1. / c).log() - (expected + 1. / c).log())
            last = size
        return out

    @torch.no_grad()
    def terms(
        self,
        name: str,
        features: Tensor | None = None,
        scales: tuple[int, ...] = (4, 16, 64, 256),
        mismatch: bool = False,
    ) -> dict[str, Tensor]:
        """Read all probes for prediction. With no features, leave out each probe itself."""
        if not scales or sorted(set(scales)) != list(scales) or scales[0] < 1:
            raise ValueError("Expected strictly increasing neighborhood sizes")
        fit = features is None
        if fit:
            z = self.keys
        else:
            if features.ndim != 2 or not len(features) or features.size(1) != self.keys.size(1):
                raise ValueError("Incompatible probe and query features")
            z = features.float() - self.center
            if self.unit:
                z = F.normalize(z, dim=-1)
        if mismatch:
            z = z.roll(1, 1)
        exclude = torch.arange(len(z), device=z.device) if fit else None
        near = nearest_keys(self.keys, z, min(scales[-1], len(self.keys) - 1), score_cells(z), exclude)
        width = max(1, (1 << 22) // (near.size(1) * self.probability.size(1)))
        chunks = [self._signals(a, name, scales) for a in near.split(width)]
        return {key: torch.cat([item[key] for item in chunks]) for key in chunks[0]}
