"""Paired readout measurements for query calibration, with immutable support scores.

Use via study_rars_refit_class.py on the internal training splits. Compare
against the shared five-group likelihood. No reception of validation labels.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from _rars_evidence_transform import regularize
from _rars_value_fit import Measurements, Readout, _center, _newton, estimate, importance
from study_rars_value import phase


MAIN = ("paired", "full", "refit", "response")
MODES = ("old", *MAIN, "permuted", "query_full")


# ---- A supervised placebo in the calibration set only, no changes to held-out inputs
def _shuffle(y: Tensor) -> Tensor:
    rng = torch.Generator(device=y.device).manual_seed(6301)
    source = torch.argsort(y, stable=True)
    mixed = torch.randperm(len(y), generator=rng, device=y.device)
    mixed = mixed[torch.argsort(y[mixed], stable=True)]
    index = torch.empty_like(mixed)
    index[source] = mixed
    return index


def _fit_change(
    design: Measurements,
    target: Tensor,
    population: Tensor,
    dest: Measurements,
    weight: Tensor,
    diff: Measurements,
    delta: Measurements,
) -> tuple[Tensor, Tensor]:
    """Use the original units of each contrast for the change in that contrast."""
    c = len(population)
    bias = (population.float()+1.).log()
    bias -= bias.mean()
    widths = [t.size(2) for t in design]
    columns = torch.cat([bias.new_full((w,), w**.5) for w in widths[:-1]])
    base = torch.cat(design[:-1], 2)
    unit = base.var(0).mean(0).sqrt().clamp_min(.1)*columns
    center = base.mean(0)
    x = torch.cat(((base-center)/unit, design[-1]-bias[:, None]), 2)
    del base
    shift = torch.cat((torch.cat(diff[:-1], 2)/unit, diff[-1]), 2)
    w = _newton(torch.cat((x, shift), 2), target, weight/weight.mean(), bias, 4.)
    del x, shift
    out = torch.cat(((torch.cat(dest[:-1], 2)-center)/unit, dest[-1]-bias[:, None]), 2)
    inc = torch.cat((torch.cat(delta[:-1], 2)/unit, delta[-1]), 2)
    plain, change = w[c:].chunk(2)
    parts = torch.stack([g.sum(2) for g in (out*plain+inc*change).split(widths, 2)], 2)
    return _center(bias+w[:c]+parts.sum(2)), parts


def _score(
    mode: str,
    y: Tensor,
    u: Tensor,
    order: Tensor,
    active: Measurements,
    held: Measurements,
    whole: Measurements,
    expanded: Measurements,
) -> tuple[Tensor, Tensor]:
    k, c = len(y), active[0].size(1)
    pop = torch.bincount(u, minlength=c)+torch.bincount(y[order], minlength=c)*(k/len(order))
    labels = torch.cat((y[order], u))
    weights = torch.cat((.5*importance(y[order], pop), .5*importance(u, pop)))
    if mode in ("old", "query_full"):
        fit = held
    elif mode in ("full", "refit"):
        fit = expanded
    elif mode in ("paired", "response", "permuted"):
        fit = [.5*(b+d) for b, d in zip(held, expanded, strict=True)]
    else:
        raise ValueError(mode)
    design = [torch.cat((a[order], b)) for a, b in zip(active, fit, strict=True)]
    dest = whole if mode in ("refit", "query_full") else [
        .5*(a[k:]+d) for a, d in zip(active, whole, strict=True)
    ]
    if mode not in ("response", "permuted"):
        return estimate(design, labels, pop, dest, 4., weights)
    shift = [.5*(c-b) for b, c in zip(held, expanded, strict=True)]
    if mode == "permuted":
        index = _shuffle(u)
        shift = [g[index] for g in shift]
    diff = [torch.cat((torch.zeros_like(a[:k]), d)) for a, d in zip(active, shift, strict=True)]
    delta = [.5*(d-a[k:]) for a, d in zip(active, whole, strict=True)]
    return _fit_change(design, labels, pop, dest, weights, diff, delta)


# ---- The only new quantities used by downstream code are the query scores
@torch.no_grad()
def candidates(
    y: Tensor,
    u: Tensor,
    order: Tensor,
    measurements: list[Measurements],
    corrected: Measurements,
    old: Readout,
    meter: dict,
) -> Iterator[tuple[str, Readout]]:
    """Replace the query slice and verify all pre-existing evidence exactly."""
    active, held, whole = [regularize(g, "base_root") for g in measurements]
    expanded = regularize([g.to(y.device) for g in corrected], "base_root")
    if len(held) != 5 or any(a.shape != b.shape for a, b in zip(held, expanded, strict=True)):
        raise ValueError("Mismatched refit coordinates")
    k = len(y)
    for mode in MODES:
        with phase(meter, mode):
            logits, parts = _score(mode, y, u, order, active, held, whole, expanded)
        if mode == "old" and not (torch.equal(logits, old.logits[k:]) and torch.equal(parts, old.parts[k:])):
            raise ValueError("Changed original calibration")
        new = Readout(torch.cat((old.logits[:k], logits)), torch.cat((old.parts[:k], parts)))
        if (not torch.equal(new.parts[:k], old.parts[:k]) or not torch.equal(new.logits[:k], old.logits[:k])
                or not torch.isfinite(logits).all() or not torch.isfinite(parts).all()):
            raise ValueError("Invalid or non-isolated calibration")
        yield mode, new
