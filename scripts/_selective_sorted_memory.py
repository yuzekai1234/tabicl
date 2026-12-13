"""A no-tree, no-vector-search readout to test the cost of the shallow stage.

Use with study_selective_sorted_memory.py. All label counts, feature ordering
and class moments originate from U. K trains a small cross-fitted calibration
on those fixed channels, then participates in exactly one neural context.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from _selective_key_memory import KeyMemory
from _selective_moments import ClassMoments, GlobalEvidence
from tabicl._model._anchor_fold import FoldReadout
from tabicl._model._axis_regions import column_scale_gain


# ---- Read all U labels along three detail-sensitive coordinates
WIDTHS = (4, 16, 64, 256)


def _counts(values: Tensor, prefix: Tensor, probes: Tensor) -> Tensor:
    d, n = values.shape
    widths = values.new_tensor(WIDTHS, dtype=torch.long).view(1, -1, 1).clamp_max(n)
    left = torch.searchsorted(values, probes)
    right = torch.searchsorted(values, probes, right=True)
    start = (((left + right)[:, None] - widths) // 2).clamp_min(0).minimum(n - widths)
    stop = (start + widths).maximum(right[:, None]).flatten(1)
    start = start.minimum(left[:, None]).flatten(1)
    lo = torch.searchsorted(values, values.gather(1, start))
    hi = torch.searchsorted(values, values.gather(1, stop - 1), right=True)
    row = torch.arange(d, device=probes.device)[:, None]
    mass = prefix[row, hi] - prefix[row, lo]
    return mass.reshape(d * len(WIDTHS), probes.size(1), -1)


@dataclass
class SortedMemory:
    """Adaptive sorted windows, optionally augmented by two U-only lookups."""

    axes: Tensor
    values: Tensor
    prefix: Tensor
    prior: Tensor
    evidence: GlobalEvidence | None

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, y: Tensor, classes: int, seed: int, *, moments: bool = True, keys: bool = True,
    ) -> SortedMemory:
        """Fit filtered rank windows, optionally exact pairs and covariance statistics."""
        if (x.ndim != 2 or y.shape != (len(x),) or len(x) < 256 or x.size(1) < 1
                or classes < 2 or not moments and keys):
            raise ValueError("Incompatible memory or support")
        if x.size(1) <= 3:
            axes = torch.arange(x.size(1), device=x.device)
        else:
            _, gain = column_scale_gain(x, y, classes, seed)
            axes = torch.argsort(gain, descending=True, stable=True)[:3]
        values, order = x.T.index_select(0, axes).contiguous().sort()
        prefix = x.new_zeros((len(axes), len(x) + 1, classes), dtype=torch.float32)
        prefix[:, 1:].scatter_(2, y[order].long().unsqueeze(-1), 1.)
        prefix = prefix.cumsum(1)
        prior = (prefix[0, -1] + 1.) / (len(x) + classes)
        extra = None
        if moments:
            stats = ClassMoments.fit(x, y, classes)
            extra = GlobalEvidence(stats, prior, KeyMemory.fit(x, y, classes) if keys else None)
        return cls(axes, values, prefix, prior, extra)

    @property
    def width(self) -> int:
        """Return the total number of features per class."""
        return len(self.axes) * len(WIDTHS) + (self.evidence.width if self.evidence else 0)

    @torch.no_grad()
    def read(self, target: Tensor) -> Tensor:
        """Look up label mass with entire ties retained at both boundaries."""
        if target.ndim != 2 or not len(target):
            raise ValueError("Expected target rows")
        out = target.new_empty((len(target), len(self.prior), self.width), dtype=torch.float32)
        base = len(self.axes) * len(WIDTHS)
        for x, dest in zip(target.split(32768), out.split(32768)):
            query = x.T.index_select(0, self.axes).contiguous()
            count = _counts(self.values, self.prefix, query)
            terms = torch.log1p(count / (4. * self.prior))
            dest[:, :, :base] = (terms - terms.mean(2, keepdim=True)).permute(1, 2, 0)
        if self.evidence is not None:
            out[:, :, base:] = self.evidence.read(target)
        return out

    def tensors(self) -> list[Tensor]:
        """Return persistent tensor storage, excluding the predictor."""
        return [self.axes, self.values, self.prefix, self.prior] + (self.evidence.tensors() if self.evidence else [])


# ---- All K rows use their own row and native label. Only the readout is cross-fitted.
@dataclass
class SortedPrior:
    """A fitted U memory, two held-out scores and one final K calibration."""

    index: SortedMemory
    reader: FoldReadout
    active: Tensor
    order: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls, memory: SortedMemory, x: Tensor, y: Tensor, seed: int, *, terms: Tensor | None = None,
    ) -> SortedPrior:
        """Estimate the shared class-contrast coefficients for one fixed K."""
        k = len(x)
        if y.shape != (k,) or k < 2:
            raise ValueError("Insufficient active supports")
        rng = torch.Generator(device=y.device).manual_seed(seed + 143)
        order = torch.randperm(k, device=y.device, generator=rng)
        terms = memory.read(x) if terms is None else terms
        if terms.shape != (k, len(memory.prior), memory.width):
            raise ValueError("Incomplete terms")
        count = memory.prefix[0, -1]
        first, second = order.tensor_split(2)
        scores = torch.empty_like(terms[:, :, 0])
        for source, held in ((first, second), (second, first)):
            readout = FoldReadout.fit(terms[source], y[source], count, k)
            scores[held] = readout.apply(terms[held])
        return cls(memory, FoldReadout.fit(terms, y, count, k), scores, order)

    @torch.no_grad()
    def read(self, x: Tensor, active: int = 0) -> Tensor:
        """Apply the final map independently by row."""
        if not len(x) or active not in (0, len(self.active)) or active > len(x):
            raise ValueError("Invalid prefix length")
        if active == len(x):
            return self.active
        chunks = [self.active] if active else []
        for target in x[active:].split(65536):
            chunks.append(self.reader.apply(self.index.read(target)))
        return torch.cat(chunks)

    def tensors(self) -> list[Tensor]:
        """Account for the lookup and calibration without reusing activation caches."""
        return self.index.tensors() + [
            self.active, self.order, self.reader.offset, self.reader.mean, self.reader.weight,
        ]
