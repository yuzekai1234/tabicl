"""Estimate a task-specific prior using only omitted training examples.

The held-out rows inside U never reach neural computation. The outer probe
fold P, active IDs K and production queries Q are absent from the fit. This
separates a task-local shallow predictor from any training of TabICL itself.
A small regularized projection then writes previously unexplained scores
into the native row space before the first in-context block.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ._anchor_calibration import Calibration, RetrievalCalibration, _center
from ._anchor_distinct import DistinctIndex, LeafMemory
from ._anchor_order import ConditionalOrder


# ---- Internal support split and fitted prior
@dataclass
class OmittedPrior:
    """A prior learned on a strict subset of U with internal held-out calibration."""

    index: DistinctIndex
    offset: Tensor
    reader: Calibration
    tree: LeafMemory | None
    fit_ids: Tensor
    validation_ids: Tensor

    @staticmethod
    def _design(index: DistinctIndex, offset: Tensor, tree: LeafMemory | None, x: Tensor) -> dict:
        result = index.terms(x, offset.expand(len(x), -1))
        if tree is not None:
            result.update(tree.terms(x))
        return result

    @classmethod
    @torch.no_grad()
    def fit(
        cls, x: Tensor, y: Tensor, classes: int, seed: int, budget: str, limit: int = 2048, steps: int = 16,
    ) -> OmittedPrior:
        """Use held-out labels inside U to learn reliability of different scales."""
        if len(x) < 256 or y.shape != (len(x),) or limit < 1:
            raise ValueError("Expected a sufficient omitted support bank")
        gen = torch.Generator(device=x.device).manual_seed(seed + 140)
        holdout = torch.randperm(len(x), generator=gen, device=x.device)[:min(limit, len(x) // 5)]
        empty = holdout[:0]
        mem = RetrievalCalibration.fit(x, y, classes, empty, holdout, seed, steps, True, "hybrid")
        fit = mem.visible
        order = ConditionalOrder.fit(x[fit], y[fit], classes, seed, mem.column)
        # Even active-support lookups use a bounded list count. No allocation
        # proportional to the product of K and the full size of U.
        book = DistinctIndex.build(mem, order, "unique", seed, True, inverted_min_keys=1)
        tree = LeafMemory.fit(mem, seed, budget, False, x.is_cuda) if budget != "none" else None
        prior = _center((torch.bincount(y[fit].long(), minlength=classes).float() + 1.).log())
        design = cls._design(book, prior, tree, x[holdout])
        reader = Calibration.fit(design, y[holdout], ("pool", "pair", "exact", "tree"), 24.)
        return cls(book, prior, reader, tree, fit, holdout)

    @torch.no_grad()
    def read(self, x: Tensor) -> Tensor:
        """Predict independent log odds for every row in K, P and Q."""
        return self.reader.apply(self._design(self.index, self.offset, self.tree, x))

    def tensors(self) -> list[Tensor]:
        """Enumerate the fitted archive. The caller deduplicates storages."""
        values = [self.offset, self.reader.weights, self.fit_ids, self.validation_ids, *self.index.tensors()]
        if self.tree is not None:
            values.extend(self.tree.tensors())
        return values


# ---- Linear chart fitted on active features only
@dataclass
class Pullback:
    """Label-space read projection and its regularized right inverse."""

    center: Tensor
    offset: Tensor
    read: Tensor
    write: Tensor

    @classmethod
    @torch.no_grad()
    def fit(
        cls, h: Tensor, scores: Tensor, ridge: float = 1., inverse: float = .1, metric: str = "identity",
    ) -> Pullback:
        """Use isotropic, variance-scaled or covariance-aware write directions."""
        if (h.ndim != 2 or scores.ndim != 2 or not len(h) or len(h) != len(scores)
                or min(ridge, inverse) <= 0 or metric not in ("identity", "covariance", "inverse", "diagonal")):
            raise ValueError("Invalid active data or ridge metric")
        with torch.autocast(h.device.type, enabled=False):
            center, offset = h.float().mean(0), scores.float().mean(0)
            x, y = h.float() - center, scores.float() - offset
            cov = x.T @ x
            scale = cov.diagonal().mean().clamp_min(1e-5)
            matrix = cov.clone()
            matrix.diagonal().add_(ridge * scale)
            read = torch.linalg.solve_ex(matrix, x.T @ y).result
            write = read
            if metric == "covariance":
                write = cov @ read / scale
            elif metric == "inverse":
                write = torch.linalg.solve_ex(matrix, read).result * scale
            elif metric == "diagonal":
                write = cov.diagonal()[:, None] * read / scale
            gram = read.T @ write
            gram.diagonal().add_(inverse * gram.diagonal().mean().clamp_min(1e-6))
            back = torch.linalg.solve_ex(gram, write.T).result
            return cls(center, offset, read, back)

    @torch.no_grad()
    def message(self, h: Tensor, scores: Tensor, mode: str = "residual") -> Tensor:
        """Map new score innovations into row space with a frozen reference."""
        if (h.ndim != 2 or scores.shape != (len(h), len(self.offset)) or h.size(1) != len(self.center)
                or mode not in ("residual", "lift", "erase")):
            raise ValueError("Invalid input coordinates")
        with torch.autocast(h.device.type, enabled=False):
            prediction = (h.float() - self.center) @ self.read
            observed = scores.float() - self.offset
            if mode == "lift":
                delta = observed
            elif mode == "erase":
                delta = -prediction
            else:
                delta = observed - prediction
            return delta @ self.write


# ---- One message per joint forward, prefill or cache query
@dataclass
class RowMessage:
    """A local posterior and a decoder fitted on the active prefix.

    The projection is retained only for cached inference. It is independent
    of the number, order, labels and values of subsequent queries.
    """

    scores: Tensor
    active: int
    gain: float
    projection: Pullback | None = None

    @torch.no_grad()
    def __call__(self, hidden: Tensor) -> Tensor:
        """Return the displacement before any native support labels are added."""
        if (hidden.ndim != 3 or hidden.shape[:2] != (1, len(self.scores))
                or not 0 <= self.active <= len(self.scores)):
            raise ValueError("Expected one row sequence matching the posterior scores")
        if self.active:
            self.projection = Pullback.fit(hidden[0, :self.active], self.scores[:self.active])
        if self.projection is None:
            raise ValueError("A query-only update requires an active-row projection")
        return self.gain * self.projection.message(hidden[0], self.scores)[None]
