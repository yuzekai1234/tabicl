"""Continuous readout, residual writing and risk-aware fusion for frozen RARS.

Use via compare_rars_regression.py. No foundation-model parameters are fitted.
For a fixed selection A, each support score uses the complement U and
calibration labels from the other half of A. Query scores can see all labels
in the training split. Output recalibration is never used to form a row token.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from _rars_reg_data import Table
from _rars_reg_kernels import NEIGHBORS
from _rars_reg_sources import evaluate_sources
from _selective_shallow_flops import ReaderMeter
from tabicl._model._anchor_posterior import Pullback


# ---- Nonnegative minimum-error combination on held-out training predictions
def _weights(values: Tensor, labels: Tensor) -> Tensor:
    """Prune poor candidates, then iteratively drop negative affine coefficients."""
    n = len(labels)
    scale = labels.std(correction=0)
    errors = (values - labels[:, None]) / torch.where(scale > 0, scale, 1.)
    gram = errors.T @ errors / n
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


def _combine(values: Tensor, labels: Tensor, order: Tensor) -> tuple[Tensor, Tensor]:
    """Cross-fit support weights. Fit the query weights on all support rows."""
    k = len(labels)
    out = values.new_empty(len(values))
    first, second = order.tensor_split(2)
    for held, train in ((first, second), (second, first)):
        out[held] = values[held] @ _weights(values[train], labels[train])
    weights = _weights(values[:k], labels)
    out[k:] = values[k:] @ weights
    return out, weights


@dataclass
class Evidence:
    """OOF support and query coordinates, separate all-row readout and audit counters."""

    scores: Tensor
    order: Tensor
    refit: np.ndarray
    disagreement: np.ndarray
    risk: float
    weights: dict[str, float]
    costs: dict[str, dict[str, int]]
    prior_disagreement: np.ndarray | None = None

    def coordinates(self, mean: float, scale: float) -> Tensor:
        """Put scores on the selected rows' native TabICL target scale."""
        return ((self.scores - mean) / scale).float()


@torch.no_grad()
def evidence(
    table: Table,
    ids: np.ndarray,
    seed: int,
    device: str = "cuda",
    compare_prior: bool = False,
) -> Evidence:
    """Extract held-out training-row evidence before the single expensive pass."""
    n, k = len(table.y), len(ids)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or k < 4 or n - k < 4 or len(np.unique(ids)) != k
            or ids.min() < 0 or ids.max() >= n):
        raise ValueError("Need disjoint sources and calibration support with at least four rows each")
    omitted = np.setdiff1d(np.arange(n), ids)
    prior, partial = evaluate_sources(table, omitted, ids, seed, device)
    y = torch.as_tensor(table.y[ids], dtype=torch.float64, device=device)
    order = torch.as_tensor(np.random.default_rng(seed + 143).permutation(k), device=device)
    meter = ReaderMeter()
    with meter.phase("calibrate"):
        candidates = torch.stack(list(prior.values()), 1)
        scores, w = _combine(candidates, y, order)
        risk = (scores[:k] - y).square().mean().sqrt()
    prior_disagreement = None
    if compare_prior:
        with meter.phase("query"):
            prior_disagreement = ((candidates[k:] - scores[k:, None]).square() @ w).sqrt().cpu().numpy()
    # This refit is used only after ICL. It never contributes to support coordinates.
    refit, final = evaluate_sources(table, np.arange(n), ids[:0], seed, device)
    if prior.keys() != refit.keys():
        raise ValueError("Incompatible source sets")
    with meter.phase("output"):
        matrix = torch.stack([refit[name] for name in prior], 1)
        mean = matrix @ w
        spread = ((matrix - mean[:, None]).square() @ w).sqrt()
    phases = meter.report()["stages"]
    full_work = Counter(final)
    full_work.update(phases["output"])
    costs = dict(omitted=partial, refit=dict(full_work), calibration=dict(phases["calibrate"]))
    costs["diagnostic"] = dict(phases.get("query", {}))
    return Evidence(scores, order, mean.cpu().numpy(), spread.cpu().numpy(), float(risk),
                    dict(zip(prior, w.tolist())), costs, prior_disagreement)


# ---- Same residual projection as classification, in a scalar target space
@torch.no_grad()
def innovation(hidden: Tensor, z: Tensor, order: Tensor) -> tuple[Tensor, dict[str, int]]:
    """Use a separate ridge projection within each receiving fold, and all A for Q."""
    k = len(order)
    h = hidden[0].float()
    z = z[:, None]
    meter = ReaderMeter()
    with meter.phase("write"):
        delta = torch.empty_like(h)
        for fold in order.tensor_split(2):
            projection = Pullback.fit(h[fold], z[fold])
            gain = z[fold].std(correction=0).clamp(max=1.)
            delta[fold] = projection.message(h[fold], z[fold]) * gain
        projection = Pullback.fit(h[:k], z[:k])
        delta[k:] = projection.message(h[k:], z[k:]) * z[:k].std(correction=0).clamp(max=1.)
    count = meter.report()["total"]
    return delta[None], dict(count)


# ---- Estimate reliability from a single decoder pass
def fuse(
    pred: np.ndarray,
    sd: np.ndarray,
    read: Evidence,
    refit: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine training-only error, expert disagreement and the frozen quantile width."""
    shallow = read.refit if refit else read.scores[len(read.order):].cpu().numpy()
    dispersion = read.disagreement if refit else read.prior_disagreement
    if dispersion is None:
        raise ValueError("Enable the single-fit diagnostic at read time")
    width = np.maximum(sd, np.finfo(np.float64).eps * max(read.risk, 1.))
    corrected = width * (1. + NEIGHBORS / len(read.order))
    reliability = 1. / (1. + (read.risk / corrected) ** 2 + (dispersion / corrected) ** 2)
    weight = reliability / (1. + (dispersion / (2. * width)) ** 2)
    return pred + weight * (shallow - pred), weight
