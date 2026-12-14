"""Prepare reusable weighted neighbors and exact multiscale rank-window indices.

The support-only calibration fit sees the original P-excluded banks. These
indices are built for query-time use only, with the original lookup population.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

from ._anchor_calibration import RetrievalCalibration, _center
from ._anchor_metric import SupportMap
from ._anchor_order import ConditionalOrder
from ._rank_memory import _bounds
from ._routed_search import score_cells


# ---- Compile ordered support values and inclusive prefix counts
def _code(sorted_columns: Tensor, x: Tensor) -> Tensor:
    left, right = _bounds(sorted_columns, x)
    rank = 2 * left + (right > left).long()
    return (rank[0] * (2 * sorted_columns.size(1) + 2) + rank[1])[None]


@dataclass
class WindowIndex:
    """Precomputed ordered class prefixes with tie-preserving boundaries."""

    columns: tuple[int, ...]
    order: Tensor | None
    values: Tensor
    prefix: Tensor
    widths: Tensor

    @classmethod
    @torch.no_grad()
    def build(cls, x: Tensor, y: Tensor, classes: int, columns: tuple[int, ...]) -> WindowIndex:
        """Sort one or two support coordinates and accumulate support labels once."""
        if (x.ndim != 2 or not len(x) or y.shape != (len(x),) or len(columns) not in (1, 2)
                or not 0 <= min(columns) <= max(columns) < x.size(1) or classes < 2):
            raise ValueError("Expected one or two coordinates and nonempty support labels")
        selected = x[:, list(columns)]
        order = None
        if len(columns) == 2:
            order = selected.T.contiguous().sort(dim=1).values
            scores = _code(order, selected)
        else:
            scores = selected.T
        values, permutation = scores.contiguous().sort(dim=1)
        hot = F.one_hot(y[permutation[0]].long(), classes)
        prefix = F.pad(hot.cumsum(0, dtype=torch.float32), (0, 0, 1, 0))
        widths = y.new_tensor((2, 8, 32, 128), dtype=torch.long).clamp_max_(len(y))[:, None]
        return cls(columns, order, values, prefix, widths)

    @torch.no_grad()
    def logits(self, x: Tensor) -> Tensor:
        """Compute all four windows in parallel. Return (queries, classes, scales)."""
        # Avoid constructing a CPU index array during CUDA graph capture.
        selected = torch.stack([x[:, j] for j in self.columns], dim=1)
        target = selected.T.contiguous() if self.order is None else _code(self.order, selected)
        left = torch.searchsorted(self.values, target)
        right = torch.searchsorted(self.values, target, right=True)
        n = self.values.size(1)
        start = ((left + right - self.widths) // 2).clamp_min_(0).minimum(n - self.widths)
        end = (start + self.widths).maximum(right)
        start = start.minimum(left)
        order = self.values[0]
        first = torch.searchsorted(order, order[start])
        last = torch.searchsorted(order, order[end - 1], right=True)
        counts = self.prefix[last] - self.prefix[first]
        return _center((counts + 1. / self.prefix.size(1)).log()).permute(1, 2, 0)

    def group(self, x: Tensor, width: int, secondary: WindowIndex | None = None) -> Tensor:
        """Retrieve the same single or joint raw group as RankGroups.features."""
        data = self.logits(x)
        if secondary is not None:
            data = torch.cat((data[:, :, 1:3], secondary.logits(x)[:, :, 1:3]), -1)
        if data.size(1) == 2:
            data = data[:, -1:]
        return data.repeat(1, 1, (width + 3) // 4)[:, :, :width]

    def tensors(self) -> list[Tensor]:
        """Return all tensor references for cache accounting."""
        return [v for v in vars(self).values() if isinstance(v, Tensor)]


@dataclass
class EvidenceIndex:
    """Exact full-support calibration features, prepared once for reuse."""

    weights: Tensor
    bias: Tensor
    mean: Tensor
    scale: Tensor
    labels: Tensor
    membership: Tensor
    offsets: Tensor
    classes: int
    windows: WindowIndex | None
    mapping: SupportMap | None = None

    @classmethod
    @torch.no_grad()
    def build(cls, index: RetrievalCalibration, order: ConditionalOrder | None) -> EvidenceIndex:
        """Bake the diagonal distance into the full bank, leaving calibration untouched."""
        metric, x, y = index.memory, index.x, index.y
        bank = index.normalize(x)
        weights = bank * metric.precision
        bias = -(weights * bank).sum(1)
        membership = torch.zeros_like(y, dtype=torch.float32)
        membership[index.ids] = 1.
        offsets = y.new_tensor([0] + [1] * 3 + [2] * 12 + [3] * 48, dtype=torch.long) * metric.classes
        windows = None
        if order is not None:
            windows = WindowIndex.build(x, y, metric.classes, (order.first, order.second))
        elif index.column is not None:
            windows = WindowIndex.build(x, y, metric.classes, (index.column,))
        return cls(weights, bias, metric.mean, metric.scale, y.long(), membership,
                   offsets[:min(64, len(y))], metric.classes, windows, index.mapping)

    @torch.no_grad()
    def terms(self, query: Tensor, score: Tensor) -> dict[str, Tensor]:
        """Use one paired histogram followed by cumulative sums at scales 1, 4, 16 and 64."""
        if (not len(query) or query.ndim != 2
                or score.shape != (len(query), self.classes)):
            raise ValueError("Incompatible query features or class scores")
        with torch.autocast(query.device.type, enabled=False):
            features = query if self.mapping is None else self.mapping.apply(query)
            if features.size(1) != self.weights.size(1):
                raise ValueError("Wrong number of retrieval coordinates")
            z = ((features.float() - self.mean) / self.scale).clamp(-6, 6)
            tile = max(1, score_cells(self.weights) // len(self.weights))
            found = []
            for part in z.split(tile):
                distances = torch.addmm(self.bias, part, self.weights.T, alpha=2)
                found.append(distances.topk(len(self.offsets), dim=1).indices)
                del distances
            near = torch.cat(found)
            c = self.classes
            keys = self.labels[near] + self.offsets[None]
            hist = score.new_zeros(len(z), 4 * c, 2, dtype=torch.float32)
            active = self.membership[near]
            votes = torch.stack((torch.ones_like(active), active), -1)
            hist.scatter_add_(1, keys[..., None].expand_as(votes), votes)
            total, seen = hist.view(len(z), 4, c, 2).cumsum(1).unbind(3)
            prior = score.float().softmax(1)[:, None]
            pool = _center((total + 1. / c).log())
            delta = _center((total + prior + .25 / c).log() - (seen + prior + .25 / c).log())
            features = {"deep": _center(score.float())}
            for j, size in enumerate((1, 4, 16, 64)):
                features[f"pool{size}"] = pool[:, j]
                features[f"delta{size}"] = delta[:, j]
            if self.windows is not None:
                values = self.windows.logits(query)
                name = "pair" if self.windows.order is not None else "axis"
                for j, size in enumerate((2, 8, 32, 128)):
                    features[f"{name}{size}"] = values[:, :, j]
            return features

    def tensors(self) -> list[Tensor]:
        """Enumerate tensor storage for comparison with a complete KV cache."""
        values = [v for v in vars(self).values() if isinstance(v, Tensor)]
        if self.windows is not None:
            values.extend(self.windows.tensors())
        if self.mapping is not None:
            values.extend(self.mapping.tensors())
        return values
