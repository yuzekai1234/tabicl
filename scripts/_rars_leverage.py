"""Augmented minimum-norm correction using only within-receiver ridge fits.

Train-only interventions, study_rars_joint_rei.py and study_rars_reg_rei.py
with mode leverage. Evaluate leverage, shrinkage and row-scale alternatives.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_rei import Field
from _rars_transfer_rei import _assign, _prepare


def regression(x: Tensor, t: Tensor, ridge: float = 1.) -> tuple[Tensor, Tensor]:
    """Return the content read map and inverse regularized scatter (center externally)."""
    cov = x.T @ x
    cov.diagonal().add_(cov.diagonal().mean().clamp_min(1.e-7) * ridge)
    inv = torch.linalg.inv_ex(cov).inverse
    return inv @ (x.T @ t), inv


def solve(a: Tensor, r: Tensor, w: Tensor, lam: float, damping: float = 0.) -> tuple[Tensor, Tensor]:
    """Split a minimum-energy correction into the native and augmented coordinates."""
    gram = a.T @ a
    diag = gram.diagonal()
    diag.add_(lam + damping * diag.mean())
    z = r @ torch.linalg.solve_ex(gram, torch.eye(gram.size(0), device=gram.device)).result
    return z @ a.T, sqrt(lam) * (z @ w)


def leverage(h: Tensor, field: Field) -> Iterator[tuple[str, Tensor]]:
    """Use exact ridge leverages to compare in-sample and out-of-sample innovations."""
    t, radius, frame = _prepare(h, field)
    h = h.float() / radius
    output = {}
    for src, dst in _assign(field.order):
        query = isinstance(dst, slice)
        mean, offset = h[src].mean(0), t[src].mean(0)
        train = h[src] - mean
        x, z = h[dst] - mean, t[dst] - offset
        a, inv = regression(train, t[src] - offset)
        pred = x @ a
        lev = 1. / len(train) + ((x @ inv)*x).sum(1, keepdim=True).clamp_min(0.)
        denom = (1. + lev) if query else (1. - lev).clamp_min(1.e-4)
        amp = .5 * field.confidence * radius

        def put(name: str, v: Tensor) -> None:
            if name not in output:
                output[name] = torch.empty_like(h)
            output[name][dst] = v * amp

        for lam in (2, 4, 8):
            b, f = solve(a, z - pred, frame, lam)
            u = b + f
            put(f"joint{lam}", u)
            put(f"student{lam}", u / denom.sqrt())
            put(f"sqrt{lam}", u if query else u / denom.sqrt())
            put(f"loo{lam}", u if query else u / denom)
            if lam == 4:
                put("back", b)
                put("frame", f)
                put("reversed", b - f)
                put("damped", sum(solve(a, z - pred, frame, lam, .1)))
                put("scaled", u / denom)
                put("unit", u / (1. + u.square().sum(1, keepdim=True)).sqrt())
                put("soft", sum(solve(a, z - pred / (1. + lev), frame, lam)))
        d = h.size(1)
        for name, ridge in (("rank", max(1., d / len(train))), ("more", 8.), ("weak", .125)):
            a, _ = regression(train, t[src] - offset, ridge)
            put(name, sum(solve(a, z - x @ a, frame, 4.)))
    yield from output.items()
