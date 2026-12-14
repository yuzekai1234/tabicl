"""Additive and interaction kernels with training-only GCV for the frozen evidence study.

A800 entry points: study_rars_spline_kernel.py and study_rars_reg_spline_kernel.py.
A reference contains the only targets read by the estimator. The target
dimension is one for continuous responses and C for classification.
"""

from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F

from _rars_value_read import _center
from study_rars_value import phase


# ---- Reference-only arclength features and feature-level permutation baselines
MAIN = ("mixed", "main", "uniform", "fixed", "replace")
MODES = ("old", *MAIN, "duplicate")
LANDMARKS, GROUPS, BINS = 512, 64, 8


def splines(x: Tensor, q: Tensor) -> Tensor:
    """Use centered threshold integrals in rank coordinates, or exact categorical equality."""
    if x.ndim != 2 or x.size(1) != q.size(1) or not len(x):
        raise ValueError("Inconsistent source")
    n = len(x)
    source = x.T.contiguous().sort(1).values.contiguous()
    dest = torch.cat((x, q)).T.contiguous()
    left = torch.searchsorted(source, dest)
    right = torch.searchsorted(source, dest, right=True)
    # Integer dictionary in sorted order. A query outside the dictionary gets no indicator.
    idx = (source[:, 1:] != source[:, :-1]).long().cumsum(1)
    idx = F.pad(idx, (1, 0))
    positions = idx.gather(1, left.clamp_max(n-1))
    axis = torch.arange(BINS, device=x.device)
    hit = (positions[..., None] == axis) & (left != right)[..., None]
    rank = (left+right).double()/(2*n)
    ramps = (BINS*rank[..., None]-axis).clamp(0., 1.)
    z = torch.where((idx[:, -1] < BINS)[:, None, None], hit.double(), ramps)
    z = z-z[:, :n].mean(1, keepdim=True)
    scale = z[:, :n].square().sum(2).mean(1).sqrt().clamp_min(.05)
    return z/scale[:, None, None]


def select(x: Tensor, y: Tensor, q: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Retain bounded width. Compute the null target cross energy before selecting columns."""
    n = len(x)
    if n < 2 or y.ndim != 2 or len(y) != n or x.size(1) < 1:
        raise ValueError("Missing training population")
    chunk = min(96, max(1, 2**22//(BINS*n)))
    energies = []
    for part in x.split(chunk, 1):
        z = splines(part, part[:0])
        cross = (z.mT @ y).square().sum((1, 2))
        volume = z.square().sum((1, 2))
        null = volume*y.square().sum()/(n-1)
        tilt = (1.+cross/null.clamp_min(1.e-20)).sqrt()
        energies.append(torch.where(volume > 1.e-14, tilt, 0.))
    sizes = torch.cat(energies)
    indices = sizes.argsort(descending=True, stable=True)[:GROUPS]
    indices = indices[:max(1, int((sizes > 0.).sum()))]
    scores = sizes[indices].clamp_min(1.)
    z = splines(x[:, indices], q[:, indices]).transpose(0, 1)
    return z[:n], z[n:], scores


# ---- Smoothness selection. The intercept uses one effective degree of freedom.
def predict(
    fit: Tensor, other: Tensor, y: Tensor, fixed: bool = False,
) -> tuple[Tensor, float]:
    """Fit ridge on centered basis features by generalized cross-validation or a fixed penalty."""
    center = fit.mean(0)
    a = fit-center
    mean = y.mean(0)
    t = y-mean
    vals, vec = torch.linalg.eigh(a.T @ a)
    vals = vals.clamp_min(0.)
    beta = vec.T @ (a.T @ t)
    grid = fit.new_tensor([.05] if fixed else [10.**j for j in range(-4, 3)])
    denom = vals+grid[:, None]
    explained = (((vals+2*grid[:, None])/denom.square())*beta.square().sum(1)).sum(1)
    df = (vals/denom).sum(1)
    loss = (t.square().sum()-explained).clamp_min(0.)/(len(y)-1.-df).clamp_min(1.e-10).square()
    best = grid[loss.argmin()]
    weight = vec @ (beta/(vals+best)[:, None])
    value = mean+(other-center) @ weight
    if not value.isfinite().all():
        raise ValueError("Non-finite kernel prediction")
    return value, float(best)


def basis(x: Tensor, q: Tensor, importance: Tensor, centers: Tensor, arm: str) -> tuple[Tensor, Tensor]:
    """Cholesky square root of the Nyström approximation, with identical landmarks for every arm."""
    if arm not in MAIN[:-1] or x.ndim != 3 or x.size(1) != len(importance):
        raise ValueError("Invalid configuration")
    mass = torch.ones_like(importance) if arm == "uniform" else importance
    scale = (mass/mass.sum()).sqrt()[None, :, None]
    fit = (x*scale).flatten(1)
    refs = fit[centers]
    train = fit @ refs.T
    test = (q*scale).flatten(1) @ refs.T
    if arm != "main":
        train, test = (.5*(v+v.square()) for v in (train, test))
    g = train[centers]
    g.diagonal().add_(1.e-6)
    lower = torch.linalg.cholesky(g)
    return (torch.linalg.solve_triangular(lower, train.T, upper=False).T,
            torch.linalg.solve_triangular(lower, test.T, upper=False).T)


# ---- One observation, two task adapters
def extract(x: Tensor, y: Tensor, q: Tensor, c: int, seed: int, bills: dict) -> dict[str, Tensor]:
    """Fit all smoothers on this reference. No information from any other fold is required."""
    with phase(bills, "columns"):
        target = F.one_hot(y, c).double() if c else y.double()[:, None]
        a, b, tilt = select(x, target-target.mean(0), q)
        rng = torch.Generator(device=x.device).manual_seed(seed+815)
        idx = torch.randperm(len(a), device=x.device, generator=rng)[:LANDMARKS]
    bills["groups"] = len(tilt)
    result = {}
    for arm in MAIN[:-1]:
        with phase(bills, arm):
            fit, recv = basis(a, b, tilt, idx, arm)
            pred, penalty = predict(fit, recv, target, arm == "fixed")
            if c:
                value = pred.float()
                result[arm] = _center(torch.stack(
                    (value, (value.clamp_min(0)+.01/c).log(), 2.*torch.asinh(8.*(value-target.mean(0).float()))), 2))
            else:
                result[arm] = pred.flatten()
        bills[arm]["penalty"] = penalty
    return result


def extend(x: Tensor, readings: dict[str, Tensor], mode: str, pos: int, width: int) -> Tensor:
    """Replace an old coordinate or append one new coordinate at the end of its group."""
    if mode not in MODES or pos < 0 or width <= 0 or pos+width > x.size(-1):
        raise ValueError("Unknown coordinate")
    if mode == "old":
        return x
    if mode == "duplicate":
        new = x[..., pos:pos+width]
    else:
        new = readings["mixed" if mode == "replace" else mode]
        if new.ndim+1 == x.ndim:
            new = new[..., None]
    if new.shape != (*x.shape[:-1], width):
        raise ValueError("Wrong shape")
    if mode == "replace":
        return torch.cat([x[..., :pos], new, x[..., pos+width:]], -1)
    return torch.cat((x, new), -1)
