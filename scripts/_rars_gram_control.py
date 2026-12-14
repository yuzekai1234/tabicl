"""Controlled Gram replacement for training-only residual evidence experiments.

    bash scripts/run_rars_functional.sh gram gram first
    bash scripts/run_rars_unified.sh rg 4 4 1 study_rars_reg_functional.py --tag rg --mode gram

Since a shared rotation can preserve the bilateral response, control which part
of the original similarity is removed as evidence occupies a subspace. No
learned attention weights, test-side moments or new rows are used here.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_rei_recipe import SEED, STEP
from _rars_unified import EvidenceField, _inverse, _ridge


# ---- Orthogonal channels make the resulting update of row inner products explicit
def _isqrt(c: Tensor) -> Tensor:
    val, vectors = torch.linalg.eigh(.5*(c+c.T))
    return (vectors * val.clamp_min(1.e-7).rsqrt()) @ vectors.T


def polar(frame: Tensor) -> Tensor:
    """Nearest row isometry. Coordinates must fit the native dimension."""
    if frame.size(0) > frame.size(1):
        raise ValueError("Insufficient native channels")
    return _isqrt(frame @ frame.T) @ frame


def quiet(x: Tensor, w: Tensor) -> Tensor:
    """Rotate toward low-variance native feature directions using support rows only."""
    x = x - x.mean(0)
    # w - w X^T (X X^T + ridge I)^(-1) X, with a dual solve on short contexts.
    diff = w.T - _ridge(x, x @ w.T)
    return polar(diff.T)


def replace(
    x: Tensor, target: Tensor, frame: Tensor, removal: Tensor | None = None,
) -> Tensor:
    """Replace a unit subspace or its occupied part. Return an additive displacement."""
    base = x @ frame.T
    eliminate = base if removal is None else base @ removal
    return (target - eliminate) @ frame


def _occupied(signal: Tensor, native: Tensor) -> Tensor:
    # The change vanishes continuously when the evidence vanishes.
    covariance = signal.T @ signal
    noise = native.square().sum() / native.size(1)
    denom = covariance.clone()
    denom.diagonal().add_(noise.clamp_min(1.e-8))
    return torch.linalg.solve_ex(denom, covariance).result


# ---- Comparisons hold row identities, readout, prior, and hidden widths fixed
@torch.no_grad()
def candidates(h: Tensor, field: EvidenceField, lam: float) -> Iterator[tuple[str, Tensor]]:
    """At a given dose compare additive, subspace replacement and polar residual maps."""
    h, y, order = h.float(), field.scores.float(), field.order
    k, width = len(order), h.size(1)
    radius = h[:k].norm().clamp_min(1.e-6) / sqrt(k)
    x = h / radius
    w = walsh(y.size(1), width, y.device, SEED)
    q = quiet(x[:k], w)
    level = STEP * field.confidence
    results = {}
    for group in [*order.tensor_split(2), None]:
        ref = slice(k) if group is None else group
        dst = slice(k, None) if group is None else group
        a, b = x[ref].mean(0), y[ref].mean(0)
        u, z = x[ref]-a, y[ref]-b
        test, target = x[dst]-a, y[dst]-b
        p = _ridge(u, z)
        residual = target - test @ p
        gram = p.T @ p
        gram.diagonal().add_(lam)
        root = _isqrt(gram)

        def put(tag: str, delta: Tensor) -> None:
            if tag not in results:
                results[tag] = torch.empty_like(h)
            results[tag][dst] = delta * radius

        for tag, frame in (("flat", w), ("quiet", q)):
            # Keep exactly the original axis scaling as one of the endpoints.
            value = target * (level/sqrt(lam))
            occ = _occupied(z * (level/sqrt(lam)), u @ frame.T)
            put(tag, value @ frame)
            put(tag+"_replace", replace(test, value, frame))
            put(tag+"_occupied", replace(test, value, frame, occ))
            put(tag+"_innovation", level * (residual @ _inverse(p, frame, lam)))
            put(tag+"_dual", level * ((residual @ root) @ frame))
            # In the direct sum the analytic inverse has a known Gram. Restore
            # that exact metric in the actual d-dimensional folded representation.
            tilt = polar(root @ (p.T + sqrt(lam) * frame))
            put(tag+"_polar", level * ((residual @ root) @ tilt))
            put(tag+"_substitute", level * replace(test, target @ root, tilt))
            occupied = _occupied(level*(z @ root), u @ tilt.T)
            put(tag+"_limited", level * replace(test, target @ root, tilt, occupied))
    yield from results.items()
