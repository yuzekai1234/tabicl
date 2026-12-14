"""Calibration with a bounded contrast radius, confined to internal folds.

    bash scripts/run_rars_likelihood_trials.sh qrad saturation first

The identity arm matches the official calibration bit for bit. The nonlinear
basis uses one radius per row with a reference scale from the fit rows alone.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_evidence_transform import regularize
from _rars_matched import Setting, _design
from _rars_value_fit import Measurements, Readout, _center, _newton, importance


# ---- Define each exposure in the space of per-class contrasts
SCOPES = ("global", "trees", "statistics", "groups", "features")
BASES = ("bounded", "deviation", "pair")


def _energy(value: Tensor, by_feature: bool = False) -> Tensor:
    contrast = value - value.mean(1, keepdim=True)
    e = contrast.square().mean(1, keepdim=True)
    return e if by_feature else e.mean(2, keepdim=True)


def _factors(
    fit: Tensor, dest: Tensor, scope: str, widths: list[int],
) -> Iterator[tuple[Tensor, Tensor, Tensor, Tensor]]:
    ends = [0]
    for w in widths:
        ends.append(ends[-1]+w)
    if scope not in SCOPES:
        raise ValueError(scope)
    if scope == "global":
        energy = _energy(fit)
        norm = energy.mean(0, keepdim=True).clamp_min(1.e-10)
        p, q = (2./(1.+energy/norm)).sqrt(), (2./(1.+_energy(dest)/norm)).sqrt()
    for a, b in zip(ends[:-1], ends[1:], strict=True):
        x = fit[:, :, a:b]
        t = dest[:, :, a:b]
        tree = b == ends[-1]
        if (scope == "trees" and not tree) or (scope == "statistics" and tree):
            yield x, t, x.new_ones(()), t.new_ones(())
            continue
        if scope == "global":
            yield x, t, p, q
            continue
        raw, goal = x, t
        energy = _energy(raw, scope == "features")
        norm = energy.mean(0, keepdim=True).clamp_min(1.e-10)
        yield x, t, (2./(1.+energy/norm)).sqrt(), (2./(1.+_energy(goal, scope == "features")/norm)).sqrt()


def bounded(
    fit: Tensor, dest: Tensor, widths: list[int], scope: str, basis: str,
) -> tuple[Tensor, Tensor, list[int]]:
    """Transform both sides without allowing one destination to alter any other."""
    if sum(widths) != fit.shape[2] or fit.shape[1:] != dest.shape[1:] or len(fit) < 2:
        raise ValueError("Invalid group widths or reference sample")
    if basis not in BASES:
        raise ValueError(basis)
    train, test, pieces = [], [], []
    for x, y, p, q in _factors(fit, dest, scope, widths):
        if not p.ndim:
            train.append(x)
            test.append(y)
            pieces.append(x.size(2))
        elif basis == "bounded":
            train.append(x*p)
            test.append(y*q)
            pieces.append(x.size(2))
        else:
            if basis == "pair":
                train.extend((x/sqrt(2.), (p/sqrt(2.))*x))
                test.extend((y/sqrt(2.), (q/sqrt(2.))*y))
            else:
                train.extend((x, x*(p-1.)))
                test.extend((y, y*(q-1.)))
            pieces.append(2*x.size(2))
    return torch.cat(train, 2), torch.cat(test, 2), pieces


def _fits(
    x: Tensor, dest: Tensor, widths: list[int],
) -> Iterator[tuple[str, Tensor, Tensor, list[int]]]:
    yield "check", x, dest, widths
    # Materialize only one expanded calibration at a time.
    for scope in SCOPES:
        for basis in BASES:
            yield scope+"_"+basis, *bounded(x, dest, widths, scope, basis)


# ---- Original receiver folds, prevalence offsets and five groups
def proposals(
    y: Tensor, u: Tensor, order: Tensor, measurements: list[Measurements],
) -> Iterator[tuple[str, Readout]]:
    """Adjust coefficients on the calibration part of each split, never on receivers."""
    active, omitted, whole = [regularize(g, "base_root") for g in measurements]
    k, c = len(y), active[0].size(1)
    counts = torch.bincount(u, minlength=c)
    size = len(active[0])
    first, second = order.tensor_split(2)
    widths = [a.size(2) for a in active]
    results: dict[str, Readout] = {}
    for fit, recv in ((first, second), (second, first), (order, slice(k, None))):
        target = y[fit]
        pop = counts + torch.bincount(target, minlength=c) * (k / len(fit))
        w = torch.cat((.5 * importance(target, pop), .5 * importance(u, pop)))
        w = w / w.mean()
        labels = torch.cat((target, u))
        design = [torch.cat((a[fit], b)) for a, b in zip(active, omitted, strict=True)]
        if isinstance(recv, slice):
            out = [.5 * (a[k:] + b) for a, b in zip(active, whole, strict=True)]
        else:
            out = [a[recv] for a in active]
        bias = (pop.float()+1.).log()
        bias -= bias.mean()
        x, dest = _design(design, out, bias, Setting())
        del design, out
        for name, fit_x, query, shape in _fits(x, dest, widths):
            coef = _newton(fit_x, labels, w, bias, 4.)
            if name not in results:
                results[name] = Readout(dest.new_empty(size, c), dest.new_empty(size, c, len(active)))
            parts = torch.stack([g.sum(2) for g in (query * coef[c:]).split(shape, 2)], 2)
            results[name].logits[recv] = _center(bias + coef[:c] + parts.sum(2))
            results[name].parts[recv] = parts
            del fit_x, query
        del x, dest
    yield from results.items()
