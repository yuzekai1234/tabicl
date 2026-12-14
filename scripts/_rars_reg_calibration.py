"""Cross-fitted regression calibration with held-out sources in both training populations.

Use from study_rars_reg_calibration.py on the A800. There is no access to
validation targets or the model. The only receiver labels used in the scores
come from the other support split. Query refits never enter this calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from _rars_reg_reader import Evidence
from _selective_shallow_flops import ReaderMeter


MAIN = ("pool", "total", "equal", "contrast", "trace")
MODES = ("old", *MAIN, "penalty", "omitted")


# ---- Same screen, penalty and nonnegative quadratic solve as _rars_reg_reader._weights
def _solve(matrix: Tensor, n: int) -> Tensor:
    gram = matrix.clone()
    loss = gram.diagonal().clone()
    best = loss.min()
    surviving = torch.where(loss <= 2. * best + 1e-12)[0]
    gram.diagonal().add_((best + 1e-8) * (10. / n))
    penalty = .5 * min(.3, .8 / n ** .5)
    result = torch.zeros_like(loss)
    while len(surviving) > 1:
        # Equality-constrained quadratic solve in the surviving subspace.
        # G w + penalty * loss = c * 1, with 1^T w = 1.
        idx = surviving
        rhs = torch.stack((torch.ones_like(loss[idx]), penalty * loss[idx]), 1)
        direct, shift = torch.linalg.solve(gram[idx][:, idx], rhs).T
        solution = direct * ((1. + shift.sum()) / direct.sum()) - shift
        if solution.min() >= 0:
            result[idx] = solution / solution.sum()
            return result
        surviving = idx[solution > 0]
    if not len(surviving):
        raise ValueError("Empty calibration set")
    result[surviving] = 1.
    return result


@dataclass
class Moment:
    """Second error moment, its projected sampling variance and effective count."""

    value: Tensor
    noise: Tensor
    size: int


def _moment(values: Tensor, labels: Tensor, scale: Tensor) -> Moment:
    if (values.ndim != 2 or labels.shape != (len(values),) or not len(values)
            or values.size(1) < 2 or values.dtype != torch.float64):
        raise ValueError("Expected a nonempty double precision source matrix")
    e = (values-labels[:, None])/torch.where(scale > 0., scale, 1.)
    n, p = e.shape
    gram = e.T @ e / n
    projected = gram-gram.mean()
    total = e.square().sum(1).square().sum() - e.sum(1).pow(4).sum()/(p*p)
    variance = (total-n*projected.square().sum()).clamp_min(0.)/max(1, n*(n-1))
    return Moment(gram, variance, n)


def _share(first: Moment, other: Moment, mode: str) -> tuple[Tensor, Tensor, int]:
    if mode not in MODES or first.value.shape != other.value.shape:
        raise ValueError("Unknown rule or mismatched candidates")
    a, b = first.value, other.value
    m, n = first.size, other.size
    size = m+n if mode in ("total", "penalty") else m
    if mode in ("old", "penalty"):
        return a, a.new_zeros(()), size
    if mode == "omitted":
        return b, a.new_ones(()), size
    if mode == "equal":
        return .5*(a+b), a.new_tensor(.5), size
    alpha = a.new_tensor(n/(m+n))
    if mode in ("contrast", "trace") and min(n, m) > 1:
        ratio = a.new_ones(())
        if mode == "trace" and b.trace() > 0.:
            ratio = a.trace()/b.trace()
            b = b*ratio
        diff = a-b
        distance = (diff-diff.mean()).square().sum()
        variation = first.noise+other.noise*ratio.square()
        cap = torch.maximum(distance, variation)
        alpha = torch.where(cap > 0., first.noise/cap.clamp_min(1.e-100), alpha.new_zeros(()))
    return a.lerp(b, alpha), alpha, size


def coefficients(
    values: Tensor, y: Tensor, outside: Tensor, u: Tensor, mode: str,
) -> tuple[Tensor, dict]:
    """Estimate coefficients at an explicit cross-fitting boundary."""
    scale = y.std(correction=0)
    first, other = _moment(values, y, scale), _moment(outside, u, scale)
    matrix, share, n = _share(first, other, mode)
    w = _solve(matrix, n)
    if (not torch.isfinite(w).all() or w.min() < 0. or abs(w.sum()-1.) > 1.e-10 or not 0. <= share <= 1.):
        raise ValueError("Invalid moment blend or nonconvex result")
    return w, dict(share=float(share), labels=n, active=int((w > 0.).sum()), first=float(first.value.trace()),
                   second=float(other.value.trace()), noise_a=float(first.noise), noise_u=float(other.noise))


def _fit(
    basis: Tensor, y: Tensor, outside: Tensor, u: Tensor, order: Tensor, mode: str,
) -> tuple[Tensor, Tensor, list]:
    k = len(y)
    if (order.shape != (k,) or not torch.equal(order.sort().values, torch.arange(k, device=order.device))
            or basis.size(1) != outside.size(1) or len(basis) <= k or k < 2):
        raise ValueError("Different order or incompatible reference")
    scores = basis.new_empty(len(basis))
    coefs, rows = [], []
    a, b = order.tensor_split(2)
    for test, train in ((a, b), (b, a), (slice(k, None), slice(k))):
        w, stats = coefficients(basis[train], y[train], outside, u, mode)
        scores[test] = basis[test] @ w
        coefs.append(w)
        rows.append(stats)
    return scores, torch.stack(coefs), rows


# ---- Separate support information and all-row readout
@torch.no_grad()
def calibrated(
    read: Evidence,
    basis: Tensor,
    refit: Tensor,
    measured: Tensor,
    y: Tensor,
    u: Tensor,
    weights: Tensor,
    mode: str,
) -> tuple[Evidence, Tensor, dict]:
    """Return the immutable old evidence or a fully measured alternative."""
    meter = ReaderMeter()
    if (len(measured) != len(u) or basis.shape != (len(y)+len(refit), refit.size(1))
            or refit.size(1) != len(read.weights)):
        raise ValueError("Misaligned calibration and target rows")
    with meter.phase("calibrate"):
        values, coeff, information = _fit(basis, y, measured, u, read.order, mode)
        risk = (values[:len(y)]-y).square().mean().sqrt()
    with meter.phase("output"):
        forecast = refit @ coeff[-1]
        spread = ((refit-forecast[:, None]).square() @ coeff[-1]).sqrt()
    answer = replace(read, scores=values, risk=float(risk), weights=dict(zip(read.weights, coeff[-1].tolist())),
                     refit=forecast.cpu().numpy(), disagreement=spread.cpu().numpy(), prior_disagreement=None)
    if mode == "old":
        if not (torch.equal(values, read.scores) and torch.equal(weights, coeff) and answer.risk == read.risk
                and np.array_equal(answer.refit, read.refit) and np.array_equal(answer.disagreement, read.disagreement)):
            raise ValueError("Formula changed an existing endpoint")
        answer = read
    return answer, coeff, dict(folds=information, work=meter.report()["total"])
