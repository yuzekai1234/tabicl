"""Separate the reach of neighborhood retrieval from the scope of its votes.

Use via study_selective_omitted.py. The U-only index has no stored K
features, labels or queries. The comparison index uses the original
label-restoring two-fold mechanism for exactly the same U tree and windows.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from _selective_branch_pairs import PathMemory
from _selective_sorted_memory import SortedMemory
from tabicl._model._anchor_calibration import RetrievalCalibration
from tabicl._model._anchor_distinct import DistinctIndex
from tabicl._model._anchor_equality import EqualRows
from tabicl._model._anchor_fold import FoldGeometry, _unmasked
from tabicl._model._anchor_index import WindowIndex
from tabicl._model._anchor_ivf import InvertedBank
from tabicl._model._anchor_order import ConditionalOrder
from tabicl._model._anchor_ties import TiedRows
from tabicl._model._pages import _bisect


# ---- Balanced lists without a hard limit on their number
PROBES = 16
SLICES = {
    "branch": slice(0, 0),      # Sorts and tree evidence only
    "nearest": slice(0, 4),     # Multivariate neighbors on U
    "ordinal": slice(4, 8),     # Bivariate rank windows on U
    "together": slice(0, 8),    # Both
    "complete": slice(0, 10),   # Include exact matches
}


def _depth(n: int) -> int:
    if n < 1:
        raise ValueError("Need distinct keys")
    # Preserve list width on small tables; above 2^16, the number of
    # centroids and rows per list both grow on the order of sqrt(n).
    return max(0, min(n.bit_length() - 9, (n.bit_length() - 1) // 2))


def _index(
    source: RetrievalCalibration, order: ConditionalOrder, seed: int,
) -> DistinctIndex:
    x, y, metric = source.x, source.y, source.memory
    c = metric.classes
    book = EqualRows.build(x, y, c, seed)
    tied = TiedRows.from_index(book, y, c, torch.zeros_like(y, dtype=torch.bool))
    features = source.normalize(x[tied.representative])
    n = len(features)
    depth = _depth(n)
    groups = 1 << depth
    route = _bisect(features * metric.precision.sqrt(), depth, seed)
    cuts = torch.arange(groups + 1, device=x.device) * n // groups
    pos = cuts[:-1, None] + torch.arange(math.ceil(n / groups), device=x.device)
    valid = pos < cuts[1:, None]
    rows = route[pos.clamp_max(n - 1)]
    data = features[rows]
    mean = (data * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
    centers = mean * metric.precision
    keys = data * metric.precision
    bias = -(keys * data).sum(-1)
    bias.masked_fill_(~valid, -torch.inf)
    bank = InvertedBank(centers, -(centers * mean).sum(-1), rows, keys, bias, metric.mean, metric.scale, n)
    windows = WindowIndex.build(x, y, c, (order.first, order.second))
    empty = features[:0].clone()
    return DistinctIndex(empty, empty.new_empty(0), metric.mean, metric.scale, source.mapping,
                         book, tied, windows, "unique", bank)


@dataclass
class OmittedIndex:
    """Expose the disjoint U neighborhood features to the same fold calibrator."""

    base: PathMemory
    index: DistinctIndex
    mode: str = "complete"

    @classmethod
    @torch.no_grad()
    def compile(cls, geo: FoldGeometry, mode: str = "complete", arm: str = "paths") -> OmittedIndex:
        """Build one address dictionary from U-only geometry and labels."""
        if mode not in SLICES or geo.tree is None or arm not in ("paths", "tree"):
            raise ValueError("Unregistered evidence")
        source = geo.calibration
        x, y, c = source.x, source.y, source.memory.classes
        basic = SortedMemory.fit(x, y, c, geo.seed)
        base = PathMemory.from_tree(basic, geo.tree.complete, x, y, arm)
        return cls(base, _index(source, geo.order, geo.seed), mode)

    @property
    def prefix(self) -> Tensor:
        return self.base.prefix

    @property
    def prior(self) -> Tensor:
        return self.base.prior

    @property
    def width(self) -> int:
        group = SLICES[self.mode]
        return self.base.width + group.stop - group.start

    def diagnostics(self) -> dict:
        """Report unique support keys, coarse address count and slot capacity."""
        index = self.index.inverted
        centers, width = index.ids.shape
        return dict(keys=index.size, centers=centers, candidate_slots=min(PROBES, centers) * width)

    @torch.no_grad()
    def read(self, target: Tensor) -> Tensor:
        """Compute all evidence independently for each target row."""
        base = self.base.read(target)
        if self.mode == "branch":
            return base
        if self.mode == "ordinal":
            extra = self.index.windows.logits(target)
        else:
            extra = _unmasked(self.index, None, target)[:, :, SLICES[self.mode]]
        return torch.cat((base, extra), dim=2)

    def tensors(self) -> list[Tensor]:
        """List all fitted tensors exactly as used for the final posterior."""
        return self.base.tensors() + self.index.tensors()


@dataclass
class PathExtras:
    """Expose only the channels not already included in FoldBank."""

    base: PathMemory

    @property
    def width(self) -> int:
        return self.base.width - len(self.base.tree.stages)

    @property
    def prior(self) -> Tensor:
        return self.base.prior

    def read(self, x: Tensor) -> Tensor:
        """Exclude the native tree stages to avoid counting them twice."""
        a = self.base.sorted.width
        b = a + len(self.base.tree.stages)
        terms = self.base.read(x)
        return torch.cat((terms[:, :, :a], terms[:, :, b:]), dim=2)
