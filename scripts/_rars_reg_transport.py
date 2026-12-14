"""Paired error correction with matched reference sets for study_rars_reg_transport.py.

See docs/rars_reg_transport_protocol.md. Inputs are calibration-only error
matrices. Does not load a dataset, score an outcome or fit a neural network.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
from torch import Tensor

from _rars_reg_calibration import _solve
from _rars_reg_reader import Evidence, _weights
from _selective_shallow_flops import ReaderMeter


MAIN = ("transport", "standard", "slope", "screen", "budget")
MODES = ("old", *MAIN, "permuted", "mapped", "pool", "frozen")


# ---- Covariance transport at the fixed label visibility boundary
def _gram(x: Tensor) -> Tensor:
    return x.T @ x / len(x)


def _active(gram: Tensor) -> Tensor:
    loss = gram.diagonal()
    return torch.where(loss <= 2. * loss.min()+1.e-12)[0]


def _step(gram: Tensor, old: Tensor, new: Tensor, size: int) -> tuple[Tensor, float]:
    d = new-old
    energy = d @ gram @ d
    cap = len(old)*(old @ gram @ old)/size
    if energy <= cap:
        return new, 1.
    alpha = (cap.clamp_min(0.) / energy).sqrt()
    return old.lerp(new, alpha), float(alpha)


def _transport(z: Tensor, proxy: Tensor, other: Tensor, base: Tensor, mode: str) -> tuple[Tensor, float]:
    """Use the same reference members for each pair of measurements."""
    n = z.size(0)
    alpha = len(other)/(n+len(other))
    if mode in ("budget", "frozen", "pool"):
        return base.lerp(_gram(other), alpha), 0.
    if proxy.shape != (3, *z.shape):
        raise ValueError("Need three reference-aligned measurements")
    m = proxy.flatten(0, 1)
    g = _gram(m)
    out = _gram(other)
    if mode == "slope":
        diag = g.diagonal()
        b = (proxy*z[None]).mean((0, 1))/diag.clamp_min(1.e-24)
        return base.lerp(b[:, None]*out*b[None], alpha), float(b.norm())
    if mode == "permuted":
        gen = torch.Generator(device=z.device).manual_seed(716)
        z = z[torch.randperm(n, generator=gen, device=z.device)]
    h = m.T @ z.repeat(3, 1) / len(m)
    ridge = g.diagonal()
    if mode != "standard":
        ridge = ridge.mean().expand_as(ridge)
    b = torch.linalg.solve(g+torch.diag(ridge.clamp_min(1.e-24)), h)
    if mode == "mapped":
        return base.lerp(b.T @ out @ b, alpha), float(b.norm())
    return base+alpha*(b.T @ (out-g) @ b), float(b.norm())


def fit(
    basis: Tensor, y: Tensor, proxy: Tensor, outside: Tensor, u: Tensor, mode: str,
) -> tuple[Tensor, dict]:
    """Solve the original convex combination on the transformed moment."""
    if (mode not in MODES or basis.ndim != 2 or proxy.shape != (3, *basis.shape)
            or outside.size(1) != basis.size(1) or basis.dtype != torch.float64 or len(y) != len(basis)
            or len(outside) != len(u) or not len(y) or not len(u)):
        raise ValueError("Incompatible matched error groups")
    if mode == "old":
        w = _weights(basis, y)
        return w, dict(accepted=int((w > 0.).sum()), step=0., operator=0., ratio=1.)
    scale = y.std(correction=0)
    scale = torch.where(scale > 0., scale, 1.)
    z = (basis-y[:, None])/scale
    m = (proxy-y[None, :, None])/scale
    other = (outside-u[:, None])/scale
    g = _gram(z)
    keep = _active(g) if mode in ("screen", "frozen") else torch.arange(len(g), device=g.device)
    gram, norm = _transport(z[:, keep], m[:, :, keep], other[:, keep], g[keep][:, keep], mode)
    if not torch.isfinite(gram).all():
        raise ValueError("Invalid transferred moment")
    w = g.new_zeros(len(g))
    w[keep] = _solve(gram, len(y))
    step = 1.
    if mode == "budget":
        w, step = _step(g, _solve(g, len(y)), w, len(y))
    if not torch.isfinite(w).all() or abs(w.sum()-1.) > 1.e-10 or w.min() < -1.e-12:
        raise ValueError("Invalid coefficients")
    ratio = gram.trace()/g.diagonal()[keep].sum().clamp_min(1.e-24)
    return w, dict(accepted=int((w > 0.).sum()), step=step, operator=norm, ratio=float(ratio))


def cross(
    scores: Tensor, y: Tensor, proxy: Tensor, other: Tensor, u: Tensor, order: Tensor, mode: str,
) -> tuple[Tensor, Tensor, list]:
    """Compute the support and query score for disjoint training-label sets."""
    k = len(order)
    if (proxy.shape != (3, k, scores.size(1)) or len(y) != k or len(scores) <= k
            or not torch.equal(order.sort().values, torch.arange(k, device=order.device))):
        raise ValueError("Unexpected calibration split")
    result = scores.new_empty(len(scores))
    a, b = order.tensor_split(2)
    weights, receipts = [], []
    for test, train in ((a, b), (b, a), (slice(k, None), slice(k))):
        w, info = fit(scores[train], y[train], proxy[:, train], other, u, mode)
        result[test] = scores[test] @ w
        weights.append(w)
        receipts.append(info)
    return result, torch.stack(weights), receipts


# ---- Preserve the score interface from the previous experiment
@torch.no_grad()
def calibrated(
    read: Evidence,
    basis: Tensor,
    refit: Tensor,
    proxy: Tensor,
    measured: Tensor,
    y: Tensor,
    u: Tensor,
    weights: Tensor,
    mode: str,
) -> tuple[Evidence, Tensor, dict]:
    """Calibrate only using observed reference and source rows."""
    meter = ReaderMeter()
    if basis.shape != (len(y)+len(refit), refit.size(1)) or refit.size(1) != len(read.weights):
        raise ValueError("Misaligned reference or support")
    with meter.phase("calibrate"):
        values, coeff, information = cross(basis, y, proxy, measured, u, read.order, mode)
        risk = (values[:len(y)]-y).square().mean().sqrt()
    with meter.phase("output"):
        forecast = refit @ coeff[-1]
        spread = ((refit-forecast[:, None]).square() @ coeff[-1]).sqrt()
    answer = replace(read, scores=values, risk=float(risk), weights=dict(zip(read.weights, coeff[-1].tolist())),
                     refit=forecast.cpu().numpy(), disagreement=spread.cpu().numpy(), prior_disagreement=None)
    if mode == "old":
        if not (torch.equal(values, read.scores) and torch.equal(weights, coeff) and answer.risk == read.risk
                and np.array_equal(answer.refit, read.refit) and np.array_equal(answer.disagreement, read.disagreement)):
            raise ValueError("Existing calibration changed")
        answer = read
    return answer, coeff, dict(folds=information, work=meter.report()["total"])
