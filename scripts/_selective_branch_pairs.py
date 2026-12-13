"""Recover multivariate neighborhoods from intersecting decision paths.

Use via study_selective_branch_pairs.py. U fits the tree series. Every
omitted observation contributes to one histogram per pair of trees and
scale. A query reads at most 16 bins per scale. No U by K comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from _selective_sorted_memory import SortedMemory
from tabicl._model._anchor_boost import ResidualTables, _digits
from tabicl._model._anchor_distinct import LEAF_BUDGETS
from tabicl._model._anchor_graph import fit_graph


# ---- Intersect prefixes of the first and second halves of a tree series.
DEPTHS = (4, 6, 8)


def _trace(tree: ResidualTables, x: Tensor) -> Tensor:
    if x.ndim != 2 or not len(x) or x.size(1) != len(tree.cuts):
        raise ValueError("The number of input features must match the fitted tree")
    total, leaves, _ = tree.tables.shape
    digits = _digits(x.float(), tree.cuts)
    ids = torch.arange(total, device=x.device)[:, None]
    rows = torch.arange(len(x), device=x.device)[None]
    leaf = digits.new_zeros(total, len(x))
    for level in range(leaves.bit_length() - 1):
        slots = (1 << level) - 1 + leaf
        value = digits[rows, tree.columns[ids, slots]]
        leaf = leaf * 2 + (value > tree.thresholds[ids, slots])
    return leaf


def _keys(leaf: Tensor, depth: int) -> Tensor:
    if (leaf.ndim != 2 or not len(leaf) or len(leaf) % 2 or depth not in DEPTHS):
        raise ValueError("Need paired depth-eight tree indices and a supported prefix")
    if depth == DEPTHS[-1]:
        return leaf
    return leaf >> (DEPTHS[-1] - depth)


def _join(leaf: Tensor, depth: int) -> Tensor:
    a, b = _keys(leaf, depth).chunk(2)
    return (a << depth) + b


def _mass(leaf: Tensor, labels: Tensor, c: int, depth: int, paired: bool) -> Tensor:
    key = _join(leaf, depth) if paired else _keys(leaf, depth)
    counts = torch.zeros(len(key), 1 << (depth * (2 if paired else 1)), c, device=key.device)
    truth = F.one_hot(labels.long(), c).float()
    counts.scatter_add_(1, key[..., None].expand(-1, -1, c), truth[None].expand(len(key), -1, -1))
    return counts


# ---- Expose nested feature sets to the same two-fold K calibration
@dataclass
class PathMemory:
    """An ordered count index, U trees and optional intersections of their leaf paths."""

    sorted: SortedMemory
    tree: ResidualTables
    separate: Tensor | None = None
    pairs: tuple[Tensor, ...] = ()

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        sorted_memory: SortedMemory,
        x: Tensor,
        y: Tensor,
        seed: int,
        *,
        arm: str = "paths",
    ) -> PathMemory:
        """Accumulate raw counts in one shared set of tree partitions on U."""
        if arm not in ("tree", "separate", "paths") or y.shape != (len(x),) or len(x) < 256:
            raise ValueError("Invalid U branch-count request")
        stages, depth, bins, sample, rate = LEAF_BUDGETS["wide"]
        if depth != DEPTHS[-1] or stages[-1] != 32:
            raise ValueError("Requires the original wide tree budget")
        fit = fit_graph if x.is_cuda else ResidualTables.fit
        c = len(sorted_memory.prior)
        tree = fit(x, y, c, seed, stages, depth, bins, 16, sample, 3., rate, stable=True)
        return cls.from_tree(sorted_memory, tree, x, y, arm)

    @classmethod
    @torch.no_grad()
    def from_tree(
        cls, base: SortedMemory, tree: ResidualTables, x: Tensor, y: Tensor, arm: str,
    ) -> PathMemory:
        """Reuse an identical U tree series in a mechanism-only comparison."""
        if (tree.tables.shape[:2] != (32, 256) or len(base.prior) != tree.tables.size(2)
                or len(x) != base.values.size(1) or y.shape != (len(x),)
                or arm not in ("tree", "separate", "paths")):
            raise ValueError("Unmatched tree or partition")
        if arm == "tree":
            return cls(base, tree)
        c = len(base.prior)
        leaf = _trace(tree, x)
        mass = _mass(leaf, y, c, 8, False)
        pairs = tuple(_mass(leaf, y, c, d, True) for d in DEPTHS) if arm == "paths" else ()
        return cls(base, tree, mass, pairs)

    @property
    def prefix(self) -> Tensor:
        """Expose the same U population to the calibrator."""
        return self.sorted.prefix

    @property
    def prior(self) -> Tensor:
        """Return the U-only class frequencies with additive smoothing."""
        return self.sorted.prior

    @property
    def width(self) -> int:
        """Total number of support-calibrated channels per class."""
        return self.sorted.width + len(self.tree.stages) + int(self.separate is not None) + len(self.pairs)

    def _vote(self, hist: Tensor, index: Tensor) -> Tensor:
        c = hist.size(2)
        counts = hist.gather(1, index[..., None].expand(-1, -1, c))
        scores = torch.log1p(counts / (4. * self.prior)).mean(0)
        return scores - scores.mean(1, keepdim=True)

    @torch.no_grad()
    def read(self, target: Tensor) -> Tensor:
        """Obtain sorted votes, boosted scores and centered leaf likelihood ratios."""
        c, total = len(self.prior), len(self.tree.tables)
        out = target.new_empty(len(target), c, self.width, dtype=torch.float32)
        out[:, :, :self.sorted.width] = self.sorted.read(target)
        ids = torch.arange(total, device=target.device)[:, None]
        for query, dest in zip(target.split(16384), out.split(16384)):
            leaf = _trace(self.tree, query)
            level = self.tree.tables[ids, leaf].cumsum(0)
            terms = [level[j - 1] + self.tree.bias for j in self.tree.stages]
            if self.separate is not None:
                terms.append(self._vote(self.separate, leaf))
            for depth, hist in zip(DEPTHS, self.pairs):
                terms.append(self._vote(hist, _join(leaf, depth)))
            dest[:, :, self.sorted.width:] = torch.stack(terms, -1)
        return out

    def tensors(self) -> list[Tensor]:
        """Return all persistent arrays of this shallow dictionary."""
        return self.sorted.tensors() + self.tree.tensors() + (
            [self.separate] if self.separate is not None else []
        ) + list(self.pairs)
