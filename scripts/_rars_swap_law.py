"""Add a conditional class-swap likelihood in training-only calibration.

Use via study_rars_scope.py --args ... swaps. Negative contrasts pair two
calibration rows. The conditional probability of swapping the assigned classes
does not depend on class intercepts. All rows used to evaluate an estimate are
absent from its training likelihood, as in the original pooled estimator.
"""

from __future__ import annotations

from functools import partial
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

import _rars_value_fit as model
from _rars_evidence_transform import regularize
from _rars_lab import View
from _rars_latin import soft
from study_rars_scope import heads


def _contrasts(
    x: Tensor, labels: Tensor, weights: Tensor, amount: float, mode: str,
) -> tuple[Tensor, Tensor]:
    n = len(x)
    index = torch.arange(n, device=x.device)
    gen = torch.Generator(device=x.device).manual_seed(1421)
    count = 4
    right = torch.cat([torch.randperm(n, generator=gen, device=x.device) for _ in range(count)])
    left = index.repeat(count)
    use = labels[right] != labels[left]
    u, v = left[use], right[use]
    a, b = labels[u], labels[v]
    row = x[u, a] - x[u, b] + x[v, b] - x[v, a]
    w = weights[u] * weights[v]
    if mode == "uniform":
        w = torch.ones_like(w)
    # At balanced binary chance the expected curvature of a random swap is near
    # the ordinary likelihood. The relative mode normalizes equally across tables.
    scale = (n * .5 / w.sum().clamp_min(1.e-6)) if mode == "relative" else 1. / count
    return row, amount * scale * w


def solve(
    design: Tensor, target: Tensor, weight: Tensor, bias: Tensor, penalty: float, *,
    amount: float, mode: str, rate: float,
) -> Tensor:
    """Use the original line search and six Newton steps on a joint loss."""
    c = len(bias)
    truth = F.one_hot(target, c).float()
    coef = design.new_zeros(c + design.size(2))
    grid = design.new_tensor([1., .5, .25, .125, 0.])
    x, measure = _contrasts(design, target, weight, amount, mode)
    weight = weight * rate
    weighted = truth * weight[:, None]
    batch = max(1, model.MAX_CELLS // (c * len(grid)))
    for _ in range(6):
        grad, hess = model._derivatives(design, truth, weight, bias + coef[:c], coef[c:])
        prob = torch.sigmoid(x @ coef[c:])
        grad[c:] -= x.T @ (measure * (1.-prob))
        hess[c:, c:] += x.T @ (x * (measure * prob * (1.-prob))[:, None])
        hess.diagonal().add_(penalty)
        step = torch.linalg.solve_ex(hess, grad + penalty * coef).result
        choices = coef[:, None] - step[:, None] * grid
        loss = .5 * penalty * choices.square().sum(0)
        loss -= measure @ F.logsigmoid(x @ choices[c:])
        for start in range(0, len(target), batch):
            rows = slice(start, start + batch)
            trial = bias[:, None] + choices[:c] + design[rows] @ choices[c:]
            loss -= (weighted[rows, :, None] * trial.log_softmax(1)).sum((0, 1))
        coef = choices.index_select(1, loss.argmin().reshape(1)).flatten()
    return coef


def swaps(
    vs: list[View], labels: Tensor, ids: Tensor, u: Tensor, order: Tensor, design: tuple,
) -> dict:
    """Compare relative and absolute weighting with the same class prior."""
    groups = [regularize(d, "base_root") for d in design]
    raw = heads(vs, labels, ids, order, None)
    results = {}
    for tag, rate, amount in (("base", 1., 0.), ("half", .5, .5), ("weak", .8, .2), ("add", 1., 1.)):
        for mode in (("population",) if not amount else ("population", "relative", "uniform")):
            fn = partial(solve, amount=amount, mode=mode, rate=rate)
            with patch.object(model, "_newton", fn):
                r = model.pooled(labels[ids], u, order, *groups)
            written = heads(vs, labels, ids, order, r)
            for name, fields in (("on", written), ("off", raw)):
                results[f"60/{tag}_{mode}_{name}"] = soft(vs, fields, r.logits[len(ids):], .6)
    return results
