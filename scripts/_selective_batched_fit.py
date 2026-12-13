"""Share the omitted-set feature sweep and fit three disjoint regressions together.

Run study_selective_backend.py --batched in a fresh worker process. Reuse
an axis only within one estimate, guarded by tensor identity. The batched
path preserves the exact training masks but changes floating-point reduction
order. The estimator comparison records both label and probability differences.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

from tabicl._model import _anchor_fold as fold
from tabicl._model import _anchor_groups as groups


# ---- B x K x C x P. P is the number of posterior channels plus C class offsets.
@torch.no_grad()
def _solve(
    x: Tensor, labels: Tensor, offset: Tensor, importance: Tensor, penalty: float,
) -> Tensor:
    batch, k, c, p = x.shape
    if (labels.shape != (k,) or offset.shape != (batch, c) or importance.shape != (batch, k)
            or not k or penalty <= 0):
        raise ValueError("Expected nonempty padded fold designs and positive regularization")
    # Broadcast the same labels only to visible entries via exact zero weights.
    target = F.one_hot(labels.long(), c).float()[None]
    z = offset[:, None, :]
    w = x.new_zeros(batch, p, 1)
    ridge = torch.eye(p, device=x.device) * penalty
    fractions = x.new_tensor([1., .5, .25, .125, 0.])
    flat = x.flatten(1, 2)
    for _ in range(6):
        prob = (z + torch.bmm(flat, w).view(batch, k, c)).softmax(2)
        error = (prob - target) * importance[..., None]
        grad = torch.bmm(flat.transpose(1, 2), error.view(batch, -1, 1)) + penalty * w
        centered = x - (prob[..., None] * x).sum(2, keepdim=True)
        weighted = centered * (prob * importance[..., None])[..., None]
        hess = torch.bmm(centered.flatten(1, 2).transpose(1, 2), weighted.flatten(1, 2))
        step = torch.linalg.solve_ex(hess + ridge, grad).result
        candidates = w - step * fractions
        pred = z[..., None] + torch.bmm(flat, candidates).view(batch, k, c, -1)
        loss = -(pred.log_softmax(2) * (target * importance[..., None])[..., None]).sum((1, 2))
        loss += .5 * penalty * candidates.square().sum(1)
        # Close to the optimum, float32 total losses cannot order proposals.
        # Along a step bounded by 0.1 in logits, any probability ratio is
        # at most exp(0.2). The directional softmax curvature is then at
        # most exp(0.2) times its starting value, below the factor of two
        # required to guarantee a decrease for the full Newton step.
        local = (pred[..., 0] - pred[..., -1]).abs().amax((1, 2)) < .1
        chosen = torch.where(local, 0, loss.argmin(1))[:, None, None]
        w = candidates.gather(2, chosen.expand(-1, p, 1))
    return w.squeeze(2)


@torch.no_grad()
def _readers(
    terms: Tensor, visible: Tensor, labels: Tensor, u_count: Tensor, penalty: float = 24.,
) -> list[fold.FoldReadout]:
    """Fit independently for both active halves and all K at once."""
    if (terms.ndim != 4 or visible.dtype != torch.bool or terms.shape[:2] != visible.shape
            or labels.shape != terms.shape[1:2] or u_count.shape != terms.shape[2:3]):
        raise ValueError("Expected K positions in each calibrated fold")
    b, k, c, _ = terms.shape
    if not b or not k or c < 2:
        raise ValueError("Empty calibration fit")
    mask = visible.float()
    sizes = mask.sum(1, keepdim=True).clamp_min(1.)
    counts = mask @ F.one_hot(labels.long(), c).float()
    total = u_count.float() + counts * (k / sizes)
    importance = (total / counts.clamp_min(1))[:, labels.long()] * mask
    importance = importance * (sizes / importance.sum(1, keepdim=True).clamp_min(1.))
    # The hidden half does not even contribute to centering.
    mean = torch.where(visible[:, :, None, None], terms, 0.).sum(1) / sizes[..., None]
    basis = torch.eye(c, device=terms.device) - 1. / c
    centered = torch.where(visible[:, :, None, None], terms - mean[:, None], 0.)
    x = torch.cat((basis.expand(b, k, -1, -1), centered), 3)
    offset = fold._center((total + 1.).log())
    weight = _solve(x, labels, offset, importance, penalty)
    shift = offset + weight[:, :c] @ basis.T
    return [fold.FoldReadout(mean[i], shift[i], weight[i, c:]) for i in range(b)]


@torch.no_grad()
def _fit(
    x: Tensor,
    y: Tensor,
    classes: int,
    seed: int,
    budget: str,
    steps: int,
    anchors: tuple[Tensor, Tensor],
    fused_histogram: bool = False,
    *,
    exact_pairs: bool = False,
    class_moments: bool = False,
) -> fold.FoldPrior:
    features, labels = anchors
    if len(x) < 256 or y.shape != (len(x),) or len(labels) < 2:
        raise ValueError("Need at least 256 omitted rows and both active folds")
    geo = fold.FoldGeometry.fit(x, y, classes, seed, budget, steps, fused_histogram)
    bank = fold.FoldBank.build(geo, features, labels)
    count = torch.bincount(y.long(), minlength=classes)
    k = len(labels)
    rng = torch.Generator(device=x.device).manual_seed(seed + 143)
    order = torch.randperm(k, generator=rng, device=x.device)
    first, second = order.tensor_split(2)
    visible = torch.ones((3, k), dtype=torch.bool, device=x.device)
    visible[0, second] = False
    visible[1, first] = False
    terms = torch.stack([bank.training(held) for held in (second, first, order[:0])])
    dictionary = fold.KeyMemory.fit(x, y, classes) if exact_pairs else None
    if class_moments:
        prior = (count.float() + 1.) / (len(y) + classes)
        dictionary = fold.GlobalEvidence(fold.ClassMoments.fit(x, y, classes), prior, dictionary)
    if dictionary is not None:
        extra = dictionary.read(features).expand(3, -1, -1, -1)
        terms = torch.cat([terms, extra], dim=-1)
    a, b, final = _readers(terms, visible, labels, count)
    scores = x.new_empty(k, classes, dtype=torch.float32)
    scores[second] = a.apply(terms[0, second])
    scores[first] = b.apply(terms[1, first])
    if dictionary is not None:
        return fold.FoldPrior(bank.index, geo.tree, final, scores, order, dictionary=dictionary)
    return fold.FoldPrior(bank.index, geo.tree, final, scores, order)


# ---- Scope the optimization to one estimator fit in the dedicated worker
@contextmanager
def compact_fit(reuse: bool, batch: bool) -> Iterator[None]:
    """Avoid recomputing column scores on the identical U and seed."""
    compute = groups.column_scale_gain
    stored = []

    def axis(x: Tensor, y: Tensor, c: int, seed: int) -> tuple:
        if not stored:
            stored.append((x, y, c, seed, compute(x, y, c, seed)))
        a, b, n, s, result = stored[0]
        if (a is not x or b is not y or n != c or s != seed):
            raise ValueError("Reusing column scores requires the identical bank")
        return result

    with ExitStack() as scope:
        if reuse:
            scope.enter_context(patch.object(groups, "column_scale_gain", axis))
            scope.enter_context(patch.object(fold, "column_scale_gain", axis))
        if batch:
            scope.enter_context(patch.object(fold.FoldPrior, "fit", staticmethod(_fit)))
        yield
