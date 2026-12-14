"""Estimate a task-specific prior using only omitted training examples.

The held-out rows inside U never reach neural computation. The outer probe
fold P, active IDs K and production queries Q are absent from the fit. This
separates a task-local shallow predictor from any training of TabICL itself.
A small regularized projection then writes previously unexplained scores
into the native row space before the first in-context block.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from ._anchor_calibration import Calibration, RetrievalCalibration, _center
from ._anchor_distinct import DistinctIndex, LeafMemory
from ._anchor_exclusion import exclude_labels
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
    # Optional paired address books. The metric, ordered axes, tree and
    # linear readout still come from U, never from active or probe labels.
    companion: DistinctIndex | None = None
    second_offset: Tensor | None = None
    halves: tuple[Tensor, Tensor] | None = None
    exclusion: tuple[Tensor, Tensor] | None = None

    @staticmethod
    def _design(index: DistinctIndex, offset: Tensor, tree: LeafMemory | None, x: Tensor) -> dict:
        result = index.terms(x, offset.expand(len(x), -1))
        if tree is not None:
            result.update(tree.terms(x))
        return result

    @classmethod
    @torch.no_grad()
    def fit(
        cls,
        x: Tensor,
        y: Tensor,
        classes: int,
        seed: int,
        budget: str,
        limit: int = 2048,
        steps: int = 16,
        anchors: tuple[Tensor, Tensor] | None = None,
        leave_one_out: bool = False,
        fused_histogram: bool = False,
    ) -> OmittedPrior:
        """Use held-out labels inside U to learn reliability of different scales."""
        if leave_one_out and anchors is None:
            raise ValueError("Leave-one-out reads need active anchors")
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
        tree = None
        if budget != "none":
            tree = LeafMemory.fit(mem, seed, budget, False, x.is_cuda, fused_histogram=fused_histogram)
        prior = _center((torch.bincount(y[fit].long(), minlength=classes).float() + 1.).log())
        design = cls._design(book, prior, tree, x[holdout])
        reader = Calibration.fit(design, y[holdout], ("pool", "pair", "exact", "tree"), 24.)
        if anchors is None:
            return cls(book, prior, reader, tree, fit, holdout)
        # Freeze the calibration before reintroducing the holdout to the
        # address books. The reader itself never sees any active labels.
        features, labels = anchors
        if (len(labels) < 2 or labels.shape != (len(features),)
                or features.shape[1:] != x.shape[1:]):
            raise ValueError("Expected at least two matching active rows")
        del book, design

        def restore(inside: Tensor) -> tuple[DistinctIndex, Tensor]:
            z, truth = torch.cat((x, features[inside])), torch.cat((y, labels[inside]))
            rows = torch.arange(len(z), device=x.device)
            local = replace(mem, x=z, y=truth, visible=rows)
            archive = DistinctIndex.build(local, order, "unique", seed, False, inverted_min_keys=1)
            offset = _center((torch.bincount(truth.long(), minlength=classes).float() + 1.).log())
            return archive, offset

        if leave_one_out:
            ids = torch.arange(len(labels), device=x.device)
            single, offset = restore(ids)
            counts = torch.bincount(torch.cat((y, labels)).long(), minlength=classes)
            return cls(single, offset, reader, tree, fit, holdout, exclusion=(labels, counts))

        gen.manual_seed(seed + 143)
        halves = torch.randperm(len(labels), generator=gen, device=x.device).tensor_split(2)
        first, prior = restore(halves[0])
        second, offset = restore(halves[1])
        return cls(first, prior, reader, tree, fit, holdout, second, offset, halves)

    @torch.no_grad()
    def read(self, x: Tensor, active: int = 0) -> Tensor:
        """Read the active prefix once. Average archives only in paired mode.

        If active is positive, the first rows must be the complete, ordered K
        passed to fit. The tree is shared and evaluated only once per row.
        """
        if not len(x) or not 0 <= active <= len(x):
            raise ValueError("Expected a nonempty query and valid active prefix")
        if self.exclusion is not None and active:
            y, counts = self.exclusion
            if len(y) != active:
                raise ValueError("Leave-one-out reads need the entire active prefix")
            n = len(self.index.book.x)
            positions = torch.arange(n - active, n, device=x.device)
            features = exclude_labels(self.index, positions, y, counts)
            if active < len(x):
                query = self._design(self.index, self.offset, None, x[active:])
                features = {k: torch.cat((v, query[k])) for k, v in features.items()}
            if self.tree is not None:
                features.update(self.tree.terms(x))
            return self.reader.apply(features)
        if self.halves is None:
            return self.reader.apply(self._design(self.index, self.offset, self.tree, x))
        if active and sum(map(len, self.halves)) != active:
            raise ValueError("Cross-read requires the entire active prefix")
        if self.companion is None or self.second_offset is None:
            raise ValueError("Incomplete paired archive")
        terms = {}
        for book, prior, outside in (
            (self.index, self.offset, self.halves[1]),
            (self.companion, self.second_offset, self.halves[0]),
        ):
            rows = torch.cat((x[outside], x[active:])) if active else x
            partial = self._design(book, prior, None, rows)
            if not terms:
                terms = {k: v.new_zeros((len(x), v.size(1))) for k, v in partial.items() if k in self.reader.names}
            for name, out in terms.items():
                values = partial[name]
                if active:
                    out[outside] = values[:len(outside)]
                    values = values[len(outside):]
                out[active:].add_(values, alpha=.5)
        if self.tree is not None:
            terms.update(self.tree.terms(x))
        return self.reader.apply(terms)

    def tensors(self) -> list[Tensor]:
        """Enumerate the fitted archive. The caller deduplicates storages."""
        values = [self.offset, self.reader.weights, self.fit_ids, self.validation_ids, *self.index.tensors()]
        if self.tree is not None:
            values.extend(self.tree.tensors())
        if self.halves is not None and self.companion is not None and self.second_offset is not None:
            values.extend([*self.companion.tensors(), self.second_offset, *self.halves])
        if self.exclusion is not None:
            values.extend(self.exclusion)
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
            energy = cov.diagonal().mean()
            # With identical rows, float32 centering can leave a constant
            # roundoff residual. A second inversion would amplify it. In
            # that case no feature direction is identifiable; write zero.
            noise = (8. * torch.finfo(x.dtype).eps) ** 2 * center.square().mean() * len(h)
            scale = energy.clamp_min(1e-5)
            matrix = cov.clone()
            matrix.diagonal().add_(ridge * scale)
            read = torch.linalg.solve_ex(matrix, x.T @ y).result
            read = torch.where(energy > noise, read, 0.)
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
    fold_order: Tensor | None = None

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
        if self.fold_order is None:
            return self.gain * self.projection.message(hidden[0], self.scores)[None]
        if self.active < 2 or self.fold_order.shape != (self.active,):
            raise ValueError("Expected the calibration ordering of all active rows")
        # At fixed encoder states, no score in an active row's own fold
        # depends on its label. Keep the projection local to that fold too.
        # Queries use all K for the projection in either execution mode.
        h = hidden[0]
        update = h.new_zeros(h.shape, dtype=torch.float32)
        for group in self.fold_order.tensor_split(2):
            x, z = h[group], self.scores[group]
            update[group] = Pullback.fit(x, z).message(x, z)
        if self.active < len(h):
            update[self.active:] = self.projection.message(h[self.active:], self.scores[self.active:])
        return self.gain * update[None]


# ---- Support-side damping for the paired calibration recipe
def _resolution_gain(scores: Tensor, *, variance: bool = False) -> Tensor:
    """Estimate the fraction of class variance explained by probability dispersion."""
    if scores.ndim != 2 or not len(scores) or scores.size(1) < 2:
        raise ValueError("Expected one score vector per reference row")
    p = scores.float().softmax(1)
    mean = p.mean(0)
    variation = (p - mean).square().sum(1).mean()
    total = (mean * (1. - mean)).sum()
    ratio = (variation / total.clamp_min(1.e-8)).clamp(0., 1.)
    return ratio if variance else ratio.sqrt()


@dataclass
class ResolutionMessage(RowMessage):
    """Scale each support half by its own dispersion and all queries by the full K gain."""

    query_gain: Tensor | None = None
    variance: bool = False

    @torch.no_grad()
    def __call__(self, hidden: Tensor) -> Tensor:
        """Use the same support-only scale for joint and cached predictions."""
        k = self.active
        if not k:
            if self.query_gain is None:
                raise ValueError("A cached read needs the support dispersion from prefill")
            return super().__call__(hidden) * self.query_gain
        if k < 2 or self.fold_order is None:
            raise ValueError("Expected both cross-calibrated support folds")
        delta = super().__call__(hidden)
        self.query_gain = _resolution_gain(self.scores[:k], variance=self.variance)
        weight = self.scores.new_empty(len(self.scores))
        for ids in self.fold_order.tensor_split(2):
            weight[ids] = _resolution_gain(self.scores[ids], variance=self.variance)
        weight[k:] = self.query_gain
        return delta * weight[None, :, None]
