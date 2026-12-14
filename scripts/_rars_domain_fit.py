"""Cross-fit a class-shared likelihood between selected and unselected observations.

This file is a development alternative to _rars_value_fit.pooled. It retains the
original admissible labels for each receiver fold, adds a single nonnegative
quadratic penalty against changes in mean class logit at fixed class prevalence,
and can optionally account for the order of magnitude of reference-size drift.
The frozen neural model does not appear in the fit.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_value_fit import MAX_CELLS, Measurements, Readout, _center, _derivatives, importance


# ---- Small penalized system; avoid application of a dense transform to the full design
def _solve(
    design: Tensor, target: Tensor, weight: Tensor, bias: Tensor, penalty: float, constraint: Tensor, strength: float,
) -> Tensor:
    c, width = len(bias), design.size(2)
    truth = F.one_hot(target, c).float()
    theta = design.new_zeros(c + width)
    grid = design.new_tensor([1., .5, .25, .125, 0.])
    weighted = truth * weight[:, None]
    batch = max(1, MAX_CELLS // (c * len(grid)))
    matrix = torch.eye(len(theta), device=theta.device, dtype=theta.dtype) * penalty
    if strength > 0:
        matrix[c:, c:] += strength * (constraint.T @ constraint)
    for _ in range(6):
        grad, hess = _derivatives(design, truth, weight, bias + theta[:c], theta[c:])
        step = torch.linalg.solve_ex(hess + matrix, grad + matrix @ theta).result
        options = theta[:, None] - step[:, None] * grid
        loss = .5 * (options * (matrix @ options)).sum(0)
        for start in range(0, len(target), batch):
            rows = slice(start, start + batch)
            z = bias[:, None] + options[:c] + design[rows] @ options[c:]
            loss -= (weighted[rows, :, None] * z.log_softmax(1)).sum((0, 1))
        theta = options.index_select(1, loss.argmin().reshape(1)).flatten()
    if not torch.isfinite(theta).all():
        raise ValueError("Invalid coefficients")
    return theta


def _gauge(
    x: Tensor, split: int, a: Tensor, b: Tensor, conditional: Tensor | None,
) -> Tensor:
    # Difference of source means in a population balanced to the admissible counts.
    if conditional is None:
        m = torch.cat((a, -b))
        value = m @ x.flatten(1)
        return _center(value.view(1, *x.shape[1:]))[0]
    values = []
    by_class = F.one_hot(conditional, x.size(1)).float()
    for sample in (slice(None, split), slice(split, None)):
        mask = by_class[sample].T
        mask = mask / mask.sum(1, keepdim=True).clamp_min(1)
        values.append(mask @ x[sample].flatten(1))
    valid = (by_class[:split].sum(0) * by_class[split:].sum(0)) > 0
    diff = (values[0] - values[1]).view(x.size(1), *x.shape[1:])
    return _center(diff)[valid].flatten(0, 1)


# ---- Mean-score differences at common prevalence
def _estimate(
    design: Measurements, recipients: Measurements, target: Tensor, other: Tensor, population: Tensor,
    penalty: float, scale: float, treatment: str, query: bool, share: float,
) -> tuple[Tensor, Tensor]:
    c, k = len(population), len(target)
    a, b = importance(target, population), importance(other, population)
    labels = torch.cat((target, other))
    weight = torch.cat((share * a, (1.-share)*b))
    if treatment == "unbalanced":
        weight = importance(labels, population)
    weight = weight / weight.mean()
    bias = (population.float()+1.).log()
    bias -= bias.mean()
    widths = [item.size(2) for item in design]
    volume = torch.cat([bias.new_full((d,), d**.5) for d in widths[:-1]])
    observed = torch.cat(design[:-1], 2)
    size = observed.var(0).mean(0).sqrt().clamp_min(.1) * volume
    center = observed.mean(0)
    x = torch.cat(((observed-center)/size, design[-1]-bias[:, None]), 2)
    del observed
    group = labels if treatment == "conditional" else None
    delta = _gauge(x, k, a, b, group)
    count = k * len(other) / (k + len(other))
    strength = scale * count / max(1, len(delta))
    if treatment in ("center", "extrapolate"):
        x[k:] += delta
        strength = 0.
    theta = _solve(x, labels, weight, bias, penalty, delta, strength)
    del x
    obs = torch.cat(((torch.cat(recipients[:-1], 2)-center)/size, recipients[-1]-bias[:, None]), 2)
    if query and treatment == "extrapolate":
        # Use only the fixed total N, U and 2U/3 population sizes, never any query moments.
        obs -= (.5 * math.log(4/3) / math.log(3/2)) * delta
    parts = torch.stack([g.sum(2) for g in (obs*theta[c:]).split(widths, 2)], 2)
    return _center(bias + theta[:c] + parts.sum(2)), parts


def invariant(
    y: Tensor,
    u: Tensor,
    order: Tensor,
    active: Measurements,
    omitted: Measurements,
    whole: Measurements,
    *,
    treatment: str = "balanced",
    strength: float = 1.,
    penalty: float = 4.,
    share: float | None = .5,
) -> Readout:
    """Return honest calibrated scores on A and Q using a common conditional estimator.

    The penalty only sees the permissible training cases. In the balanced setting
    each source contributes half the mass after label-propensity corrections.
    With strength zero the model is the original single-likelihood control.
    """
    if (treatment not in ("balanced", "unbalanced", "conditional", "center", "extrapolate") or
            strength < 0 or penalty <= 0 or (share is not None and not 0 < share < 1)):
        raise ValueError("Invalid likelihood configuration")
    k, c = len(y), active[0].size(1)
    hist = torch.bincount(u, minlength=c)
    result = Readout(active[0].new_empty(len(active[0]), c), active[0].new_empty(len(active[0]), c, len(active)))
    first, last = order.tensor_split(2)
    for fit, recv in ((first, last), (last, first), (order, slice(k, None))):
        labels = y[fit]
        pop = hist + torch.bincount(labels, minlength=c) * (k / len(fit))
        setting = len(fit)/(len(fit)+len(u)) if share is None else share
        source = [torch.cat((a[fit], b)) for a, b in zip(active, omitted, strict=True)]
        is_query = isinstance(recv, slice)
        query = ([.5 * (a[k:] + n) for a, n in zip(active, whole, strict=True)] if is_query
                 else [a[recv] for a in active])
        z, m = _estimate(source, query, labels, u, pop, penalty, strength, treatment, is_query, setting)
        result.logits[recv], result.parts[recv] = z, m
    return result
