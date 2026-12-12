"""Compile a label-aware lookup with distinct support keys and optional replay.

A calibration lookup always uses the visible bank V = K union U. For
prediction, the address dictionary is rebuilt on all N supports. The tree
partitions and per-leaf updates remain fixed at their V-only values.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from ._anchor_boost import ResidualTables
from ._anchor_calibration import RetrievalCalibration, _center
from ._anchor_equality import EqualRows, equality_group
from ._anchor_graph import fit_graph
from ._anchor_index import WindowIndex
from ._anchor_ivf import InvertedBank
from ._anchor_leaf import replay, signals
from ._anchor_metric import SupportMap
from ._anchor_order import ConditionalOrder
from ._anchor_ties import TiedRows
from ._routed_search import score_cells


# ---- Fixed computational budgets, all fitted on the current support set
LEAF_BUDGETS = {
    "low": ((2, 6, 16), 6, 32, 8192, .35),
    "deep": ((4, 16, 48), 7, 64, 16384, .25),
    "wide": ((4, 12, 32), 8, 128, 16384, .30),
    "long": ((8, 32, 96), 7, 64, 16384, .20),
}


@dataclass
class LeafMemory:
    """Related class logits from V and optionally from K alone on the same partitions."""

    complete: ResidualTables
    aligned: ResidualTables | None

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        index: RetrievalCalibration,
        seed: int,
        budget: str,
        refit: bool,
        graph: bool,
        *,
        fused_histogram: bool = False,
    ) -> LeafMemory:
        """Fit one V-only partition and optionally replay its sequence of active leaf updates."""
        x, y, ids, v = index.x, index.y, index.ids, index.visible
        stages, depth, bins, sample, rate = LEAF_BUDGETS[budget]
        fit = fit_graph if graph else ResidualTables.fit
        if fused_histogram and not graph:
            raise ValueError("The fused histogram requires a CUDA graph fit")
        options = {"fused_histogram": True} if fused_histogram else {}
        tree = fit(x[v], y[v], index.memory.classes, seed, stages, depth, bins, 16, sample, 3., rate,
                   stable=True, **options)
        aligned = replay(tree, x[ids], y[ids], 3., rate, stable=True) if refit else None
        return cls(tree, aligned)

    def terms(self, query: Tensor) -> dict[str, Tensor]:
        """Include the active gap only when aligned estimates have been fitted."""
        total = self.complete.retrieve(query)
        terms = signals("tree", total)
        if self.aligned is not None:
            terms.update(signals("gap", total - self.aligned.retrieve(query)))
        return terms

    def tensors(self) -> list[Tensor]:
        """Return retained tensors for deduplicated storage accounting."""
        return self.complete.tensors() + ([] if self.aligned is None else self.aligned.tensors())


# ---- The vote at each unique feature vector is a full probability vector
@dataclass
class DistinctIndex:
    """A support-only weighted distance map with one key per different feature vector."""

    weights: Tensor
    bias: Tensor
    mean: Tensor
    scale: Tensor
    mapping: SupportMap | None
    book: EqualRows
    tied: TiedRows
    windows: WindowIndex | None
    mode: str
    inverted: InvertedBank | None = None

    @classmethod
    @torch.no_grad()
    def build(
        cls,
        index: RetrievalCalibration,
        order: ConditionalOrder | None,
        mode: str,
        seed: int,
        holdout: bool,
        inverted_min_keys: int = 0,
    ) -> DistinctIndex:
        """Compile the probe-free or all-support dictionary with exactly the same metric."""
        x, y, metric = index.x, index.y, index.memory
        active = torch.zeros(len(x), device=x.device, dtype=torch.bool)
        active[index.ids] = True
        if holdout:
            x, y, active = x[index.visible], y[index.visible], active[index.visible]
        book = EqualRows.build(x, y, metric.classes, seed)
        tied = TiedRows.from_index(book, y, metric.classes, active)
        bank = index.normalize(x[tied.representative])
        inverted = None
        if inverted_min_keys and len(bank) >= inverted_min_keys:
            # This index only prunes shallow candidate distances. Keep
            # the exact dictionary and rank histograms for every row.
            memory = replace(metric, bank=bank, labels=bank.new_zeros(len(bank), dtype=torch.long))
            inverted = InvertedBank.build(memory, seed, 256)
            weights, bias = bank.new_empty((0, bank.size(1))), bank.new_empty(0)
        else:
            weights = bank * metric.precision
            bias = -(weights * bank).sum(1)
        windows = None
        if order is not None:
            windows = WindowIndex.build(x, y, metric.classes, (order.first, order.second))
        return cls(weights, bias, metric.mean, metric.scale, index.mapping, book, tied, windows, mode, inverted)

    @torch.no_grad()
    def neighbors(self, query: Tensor) -> Tensor:
        """Score all distinct keys, or search sixteen balanced lists per row."""
        raw = query if self.mapping is None else self.mapping.apply(query)
        if self.inverted is not None:
            return self.inverted.search(raw, 64, 16)
        z = ((raw.float() - self.mean) / self.scale).clamp(-6, 6)
        k = min(len(self.weights), 64)
        width = max(1, score_cells(self.weights) // len(self.weights))
        result = []
        for part in z.split(width):
            distances = torch.addmm(self.bias, part, self.weights.T, alpha=2)
            result.append(distances.topk(k, dim=1).indices)
            del distances
        return torch.cat(result)

    @torch.no_grad()
    def terms(self, query: Tensor, scores: Tensor) -> dict[str, Tensor]:
        """Use the same evidence definition for probes and real queries."""
        if not len(query) or scores.shape != (len(query), self.tied.full.size(1)):
            raise ValueError("Incompatible query features or class scores")
        with torch.autocast(query.device.type, enabled=False):
            output = {"deep": _center(scores.float())}
            near = self.neighbors(query)
            output.update(self.tied.terms(scores.float(), near, self.mode))
            if self.windows is not None:
                data = self.windows.logits(query)
                output.update({f"pair{width}": data[..., j] for j, width in enumerate((2, 8, 32, 128))})
            exact = equality_group(self.book.counts(query), "label")
            output.update(exact1=exact[..., 0], exact16=exact[..., 1])
            return output

    def tensors(self) -> list[Tensor]:
        """Include both spatial and equality dictionaries, with the shared metric map."""
        values = [self.weights, self.bias, self.mean, self.scale, *self.book.tensors(), *self.tied.tensors()]
        if self.inverted is not None:
            values.extend(v for v in vars(self.inverted).values() if isinstance(v, Tensor))
        if self.windows is not None:
            values.extend(self.windows.tensors())
        if self.mapping is not None:
            values.extend(self.mapping.tensors())
        return values
