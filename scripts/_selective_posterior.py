"""Estimate a task-specific prior using only omitted training examples.

The held-out rows inside U never reach neural computation. The outer probe
fold P, active IDs K and production queries Q are absent from the fit. This
separates a task-local shallow predictor from any training of TabICL itself.
Used by study_selective_posterior.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration, _center
from tabicl._model._anchor_distinct import DistinctIndex, LeafMemory
from tabicl._model._anchor_groups import GroupScale
from tabicl._model._anchor_order import ConditionalOrder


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


# ---- Encode the prior as ordinary input features or a row displacement
def encode_prior(logits: Tensor, k: int, width: int, mode: str) -> Tensor:
    """Normalize only on active rows, with one group per class contrast."""
    if logits.ndim != 2 or not 0 < k < len(logits) or width < 1:
        raise ValueError("Invalid prior or support size")
    score = _center(logits)
    prob = score.softmax(1)
    c = 1 if logits.size(1) == 2 else logits.size(1)
    if mode == "mixed":
        values = (score, prob, (prob * (1 - prob)).sqrt(), prob.clamp_min(1e-6).log())
    elif mode == "score":
        values = (score,)
    elif mode == "prob":
        values = (prob,)
    else:
        raise ValueError("Unknown prior representation")
    data = torch.stack([values[j % len(values)][:, -c:] for j in range(width)], -1)
    return GroupScale.fit(data, k).transform(data)


def align_prior(h: Tensor, scores: Tensor, k: int, ridge: float = 1.) -> Tensor:
    """Fit a linear posterior decoder on K then write back its unexplained component.

    Use the least-squares direction in corresponding row coordinates. Only the
    offset is returned. The native label projection and labels remain unchanged.
    """
    if h.ndim != 2 or scores.ndim != 2 or not 0 < k < len(h) or len(h) != len(scores) or ridge <= 0:
        raise ValueError("Expected matched hidden states and class logits")
    with torch.autocast(h.device.type, enabled=False):
        x = h.float() - h[:k].float().mean(0)
        y = scores.float() - scores[:k].float().mean(0)
        cov = x[:k].T @ x[:k]
        cov.diagonal().add_(ridge * cov.diagonal().mean().clamp_min(1e-5))
        w = torch.linalg.solve_ex(cov, x[:k].T @ y[:k]).result
        gram = w.T @ w
        gram.diagonal().add_(.1 * gram.diagonal().mean().clamp_min(1e-6))
        reverse = torch.linalg.solve_ex(gram, w.T).result
        return (y - x @ w) @ reverse
