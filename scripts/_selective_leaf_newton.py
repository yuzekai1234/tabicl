"""Post-fit a shallow residual in the existing tree leaf coordinates.

Used only by study_selective_leaf_newton.py. The tree geometry is fitted
on U. Each correction is estimated on the visible K labels of its fold.
Use a single regularized multinomial Newton step, with a matrix-free
preconditioned CG solve over the sparse indicator design.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from tabicl._model._anchor_boost import ResidualTables, _digits
from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_fold import FoldBank, FoldReadout


# ---- Sparse leaf features, grouped into buckets only once
PENALTIES = {"low": 8., "mid": 48., "high": 256.}


@torch.no_grad()
def _leaves(tree: ResidualTables, x: Tensor) -> Tensor:
    """Return global leaf addresses, with a separate block for each tree."""
    t, leaves, _ = tree.tables.shape
    if x.ndim != 2 or not len(x) or x.size(1) != len(tree.cuts):
        raise ValueError("Mismatched tree features")
    ids = torch.arange(t, device=x.device)[:, None]
    outputs = []
    for part in x.split(32768):
        z = _digits(part.float(), tree.cuts)
        rows = torch.arange(len(part), device=z.device)[None]
        a = z.new_zeros(t, len(part))
        for level in range(leaves.bit_length() - 1):
            i = (1 << level) - 1 + a
            a = 2 * a + (z[rows, tree.columns[ids, i]] > tree.thresholds[ids, i])
        outputs.append((ids * leaves + a).T)
    return torch.cat(outputs).contiguous()


@dataclass
class _Sparse:
    ids: Tensor
    rows: Tensor
    offsets: Tensor

    @classmethod
    def make(cls, ids: Tensor, size: int) -> _Sparse:
        if ids.ndim != 2 or not ids.numel() or size < ids.size(1):
            raise ValueError("Expected a nonempty sparse address matrix")
        keys = ids.flatten()
        ordered = keys.argsort(stable=True)
        counts = torch.bincount(keys, minlength=size)
        return cls(ids, ordered // ids.size(1), F.pad(counts.cumsum(0), (1, 0)))

    def transpose(self, values: Tensor) -> Tensor:
        """Apply the transposed design by ordered segmented summation."""
        return torch.segment_reduce(values[self.rows], "sum", offsets=self.offsets, unsafe=True)

    def linear(self, weights: Tensor) -> Tensor:
        """Sum the active coefficients of each row."""
        return weights[self.ids].sum(1)


# ---- Full softmax curvature with a diagonal preconditioner
@torch.no_grad()
def _step(
    design: _Sparse, logits: Tensor, labels: Tensor, importance: Tensor, penalty: float, steps: int = 8,
) -> Tensor:
    if (steps < 1 or penalty <= 0 or logits.ndim != 2 or len(design.ids) != len(logits)
            or labels.shape != importance.shape or labels.shape != logits.shape[:1]):
        raise ValueError("Inconsistent calibration problem")
    prob = logits.softmax(1)
    weight = importance[:, None]
    target = F.one_hot(labels.long(), prob.size(1)).to(prob.dtype)
    grad = design.transpose(weight * (target - prob))
    diagonal = design.transpose(weight * prob * (1. - prob)) + penalty
    solution = torch.zeros_like(grad)
    direction = grad / diagonal
    energy = (grad * direction).sum()
    for _ in range(steps):
        update = design.linear(direction)
        curvature = weight * prob * (update - (prob * update).sum(1, keepdim=True))
        applied = design.transpose(curvature) + penalty * direction
        rate = energy / (direction * applied).sum().clamp_min(1.e-22)
        solution = solution + rate * direction
        grad = grad - rate * applied
        preconditioned = grad / diagonal
        remaining = (grad * preconditioned).sum()
        direction = preconditioned + (remaining / energy.clamp_min(1.e-22)) * direction
        energy = remaining
    return solution


@torch.no_grad()
def _corrections(bank: FoldBank, order: Tensor, query: Tensor) -> dict[str, Tensor]:
    """Fit corrections to each writable fold without using any of its labels."""
    geo = bank.geometry
    if not geo.tree or not len(query):
        raise ValueError("Expected the original shallow tree and at least one evaluation row")
    k = len(bank.y)
    tree = geo.tree.complete
    t, leaves, c = tree.tables.shape
    count = torch.bincount(geo.calibration.y.long(), minlength=c)
    ids = _leaves(tree, torch.cat((bank.x, query)))
    updates = {key: query.new_zeros(len(ids), c, dtype=torch.float32) for key in PENALTIES}
    first, second = order.tensor_split(2)
    full = torch.arange(k, device=query.device)
    for source, held in ((first, second), (second, first), (full, full[:0])):
        y = bank.y[source].long()
        terms = bank.training(held)[source]
        w = FoldReadout.fit(terms, y, count, k)
        logits = w.apply(terms)
        freq = torch.bincount(y, minlength=c)
        total = count.float() + freq.float() * (k / len(source))
        importance = (total / freq.clamp_min(1))[y]
        design = _Sparse.make(ids[source], t * leaves)
        dest = held if len(held) else torch.arange(k, len(ids), device=query.device)
        for key, penalty in PENALTIES.items():
            weights = _step(design, logits, y, importance / importance.mean(), penalty)
            correction = weights[ids[dest]].sum(1)
            updates[key][dest] = _center(correction.clamp(-2., 2.))
    return updates
