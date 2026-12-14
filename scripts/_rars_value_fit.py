"""Shared conditional likelihood for study_rars_value.py.

All targets here belong to training rows. The design consists of class contrasts
with one coefficient per observed quantity and one intercept per original class.
The intercept has a closed-form Hessian block, so no row-wise one-hot design matrix
of shape (rows, classes, classes) is built. Large fits accumulate in bounded tiles.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


# ---- Linear algebra of a weighted multinomial likelihood
Measurements = list[Tensor]
MAX_CELLS = 2**24


def _center(x: Tensor) -> Tensor:
    return x - x.mean(1, keepdim=True)


def _derivatives(
    design: Tensor,
    target: Tensor,
    weight: Tensor,
    intercept: Tensor,
    coef: Tensor,
) -> tuple[Tensor, Tensor]:
    """Accumulate both intercept and feature curvature without duplicating the identity."""
    _, classes, width = design.shape
    g = coef.new_zeros(classes + width)
    h = coef.new_zeros(len(g), len(g))
    batch = max(1, MAX_CELLS // (classes * width))
    for first in range(0, len(target), batch):
        ids = slice(first, first + batch)
        x = design[ids]
        w = weight[ids, None]
        prob = (intercept + x @ coef).softmax(1)
        mass = prob * w
        error = (prob - target[ids]) * w
        centered = x - (prob[:, :, None] * x).sum(1, keepdim=True)
        weighted = mass[:, :, None] * centered
        g[:classes] += error.sum(0)
        g[classes:] += x.flatten(0, 1).T @ error.flatten()
        h[:classes, :classes] += mass.sum(0).diag() - prob.T @ mass
        h[:classes, classes:] += weighted.sum(0)
        h[classes:, classes:] += centered.flatten(0, 1).T @ weighted.flatten(0, 1)
    h[classes:, :classes] = h[:classes, classes:].T
    return g, h


def _newton(
    design: Tensor, target: Tensor, weight: Tensor, bias: Tensor, penalty: float,
) -> Tensor:
    """Six Newton updates with the same backtracking grid as the development estimator."""
    classes = len(bias)
    truth = F.one_hot(target, classes).float()
    coef = design.new_zeros(classes + design.size(2))
    grid = design.new_tensor([1., .5, .25, .125, 0.])
    weighted = truth * weight[:, None]
    batch = max(1, MAX_CELLS // (classes * len(grid)))
    for _ in range(6):
        grad, hess = _derivatives(design, truth, weight, bias + coef[:classes], coef[classes:])
        hess.diagonal().add_(penalty)
        step = torch.linalg.solve_ex(hess, grad + penalty * coef).result
        options = coef[:, None] - step[:, None] * grid
        loss = .5 * penalty * options.square().sum(0)
        for start in range(0, len(target), batch):
            rows = slice(start, start + batch)
            trial = bias[:, None] + options[:classes] + design[rows] @ options[classes:]
            loss -= (weighted[rows, :, None] * trial.log_softmax(1)).sum((0, 1))
        coef = options.index_select(1, loss.argmin().reshape(1)).flatten()
    return coef


def estimate(
    design: Measurements,
    labels: Tensor,
    population: Tensor,
    test: Measurements,
    penalty: float = 4.,
    importance: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Fit one conditional likelihood and return its score and additive contributions.

    Each entry in the input list has dimensions rows, classes and channels. The last
    entry consists of tree log probabilities, already in log-odds units. Only the
    training side determines the scale, location and class propensity weights.
    """
    c = len(population)
    if len(design) != len(test) or len(design) < 2:
        raise ValueError("Missing likelihood measurements")
    counts = torch.bincount(labels, minlength=c)
    weights = (population / counts.clamp_min(1))[labels] if importance is None else importance
    weights = weights / weights.mean()
    bias = (population.float() + 1.).log()
    bias -= bias.mean()
    widths = [t.size(2) for t in design]
    columns = torch.cat([bias.new_full((w,), w**.5) for w in widths[:-1]])
    observed = torch.cat(design[:-1], 2)
    scale = observed.var(0).mean(0).sqrt().clamp_min(.1) * columns
    mean = observed.mean(0)
    x = torch.cat(((observed - mean) / scale, design[-1] - bias[:, None]), 2)
    del observed
    w = _newton(x, labels, weights, bias, penalty)
    del x
    features = torch.cat(((torch.cat(test[:-1], 2) - mean) / scale, test[-1] - bias[:, None]), 2)
    parts = torch.stack([g.sum(2) for g in (features * w[c:]).split(widths, 2)], 2)
    score = _center(bias + w[:c] + parts.sum(2))
    if not torch.isfinite(score).all() or not torch.isfinite(parts).all():
        raise ValueError("Nonfinite calibrated evidence")
    return score, parts


# ---- Pointwise extrapolation from two distributions of the same measurements
@dataclass(frozen=True)
class Readout:
    """Per-row evidence and its channel decomposition, in original class coordinates."""

    logits: Tensor
    parts: Tensor


@dataclass(frozen=True)
class Pair:
    """An active-row fit and a population fit that share all measurements."""

    active: Readout
    population: Readout
    order: Tensor

    def combine(self, weight: float = .5) -> Readout:
        """Use the same mixture for both the direct score and the signed contributions."""
        a, b = self.active, self.population
        return Readout((1. - weight) * a.logits + weight * b.logits, (1. - weight) * a.parts + weight * b.parts)


def calibrate(
    y: Tensor,
    u: Tensor,
    order: Tensor,
    active: Measurements,
    omitted: Measurements,
    whole: Measurements,
) -> Pair:
    """Estimate both likelihoods without using labels of the receiving half.

    Parameters
    ----------
    y, u : Tensor
        Active and omitted training labels in original class coordinates.
    order : Tensor
        A fixed random permutation of the active row positions.
    active : list of Tensor
        Measurements from U, evaluated at A followed by Q.
    omitted : list of Tensor
        Internal out-of-fold measurements from U at all rows of U.
    whole : list of Tensor
        Measurements from all training rows, evaluated only at Q.
    """
    k, c = len(y), active[0].size(1)
    if (len(order) != k or min(k, len(u)) < 4 or len(active) != len(omitted)
            or len(active) != len(whole) or not torch.equal(order.sort().values, torch.arange(k, device=y.device))):
        raise ValueError("Expected matching lists of measurements and a permutation of A")
    for a, b, n in zip(active, omitted, whole):
        if (len(a) - k != len(n) or len(b) != len(u) or a.shape[1:] != b.shape[1:] or a.shape[1:] != n.shape[1:]):
            raise ValueError("Inconsistent receiver shapes")
    hist = torch.bincount(u, minlength=c)
    one, two = order.tensor_split(2)
    size = len(active[0])
    result = [Readout(active[0].new_empty(size, c), active[0].new_empty(size, c, len(active))) for _ in range(2)]
    # Keep the original row order in the final fit to permit exact split replay.
    for fit, recv in ((one, two), (two, one), (torch.arange(k, device=y.device), slice(k, None))):
        target = y[fit]
        total = hist + torch.bincount(target, minlength=c) * (k / len(fit))
        x = [v[fit] for v in active]
        dest = [v[recv] for v in active]
        a0, m0 = estimate(x, target, total, dest)
        extra = [torch.cat(pair) for pair in zip(omitted, x)]
        test = whole if isinstance(recv, slice) else dest
        a1, m1 = estimate(extra, torch.cat((u, target)), total, test)
        result[0].logits[recv], result[0].parts[recv] = a0, m0
        result[1].logits[recv], result[1].parts[recv] = a1, m1
    return Pair(*result, order)


def importance(target: Tensor, population: Tensor) -> Tensor:
    """Match class prevalences and return unit total mass for one observation source."""
    counts = torch.bincount(target, minlength=len(population))
    weight = (population / counts.clamp_min(1))[target]
    return weight / weight.sum()


def pooled(
    y: Tensor,
    u: Tensor,
    order: Tensor,
    active: Measurements,
    omitted: Measurements,
    whole: Measurements,
    penalty: float = 4.,
    share: float = .5,
) -> Readout:
    """Fit a single likelihood with equal total mass for A and U unless specified.

    A always receives measurements from U. For Q, take the midpoint of the same
    measurements on U and N, before evaluating the common score. Receiver labels
    cannot participate in calibration of their own half.
    """
    k, c = len(y), active[0].size(1)
    counts = torch.bincount(u, minlength=c)
    one, two = order.tensor_split(2)
    if not 0. < share < 1.:
        raise ValueError("Both populations must be represented")
    size = len(active[0])
    result = Readout(active[0].new_empty(size, c), active[0].new_empty(size, c, len(active)))
    for fit, recv in ((one, two), (two, one), (order, slice(k, None))):
        target = y[fit]
        pop = counts + torch.bincount(target, minlength=c) * (k / len(fit))
        weight = torch.cat((share * importance(target, pop), (1. - share) * importance(u, pop)))
        design = [torch.cat((a[fit], b)) for a, b in zip(active, omitted)]
        if isinstance(recv, slice):
            dest = [.5 * (a[k:] + n) for a, n in zip(active, whole)]
        else:
            dest = [a[recv] for a in active]
        z, m = estimate(design, torch.cat((target, u)), pop, dest, penalty, weight)
        result.logits[recv], result.parts[recv] = z, m
    return result
