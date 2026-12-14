"""Separate a shared-support estimate from the full-row refit of the same evidence.

Usage: through study_rars_scope.py. Every active row receives precisely one
out-of-fold evaluation. All query variants share the exact query coefficients.
"""

from __future__ import annotations

import torch
from torch import Tensor

from _rars_value_fit import Measurements, Readout, estimate, importance


def paired(
    y: Tensor,
    u: Tensor,
    order: Tensor,
    active: Measurements,
    omitted: Measurements,
    whole: Measurements,
    *,
    share: float = .5,
    penalty: float = 4.,
    power: float = 1.,
) -> dict[str, Readout]:
    """Obtain U and N readouts from a single fitted multinomial likelihood."""
    k, c = len(y), active[0].size(1)
    one, two = order.tensor_split(2)
    counts = torch.bincount(u, minlength=c)
    group = active[0]
    z, m = group.new_empty(k, c), group.new_empty(k, c, len(active))
    for fit, recv in ((one, two), (two, one), (order, None)):
        target = y[fit]
        pop = counts + torch.bincount(target, minlength=c) * (k / len(fit))
        weight = torch.cat((share * importance(target, pop), (1. - share) * importance(u, pop)))
        design = [torch.cat((a[fit], b)) for a, b in zip(active, omitted)]
        if recv is None:
            dest = [torch.cat((a[k:], n)) for a, n in zip(active, whole)]
        else:
            dest = [a[recv] for a in active]
        if power != 1.:
            weight = weight * pop[torch.cat((target, u))].clamp_min(1.)**(power-1.)
        logits, parts = estimate(design, torch.cat((target, u)), pop, dest, penalty, weight)
        if recv is not None:
            z[recv], m[recv] = logits, parts
    out = {}
    for name, score, components in zip(("u", "n"), logits.chunk(2), parts.chunk(2), strict=True):
        out[name] = Readout(torch.cat((z, score)), torch.cat((m, components)))
    return out


def mix(pair: dict[str, Readout], k: int, mode: str) -> Readout:
    """Interpolate in natural parameters, without any further fitting."""
    if mode in pair:
        return pair[mode]
    u, n = pair["u"], pair["n"]
    step = {"mid": .5, "most": .75, "few": .25, "trees": .5, "local": 1., "direct": 0.}[mode]
    w = u.parts.new_full((u.parts.size(2),), step)
    if mode in ("trees", "direct"):
        w[-1] = 1.
    elif mode == "local":
        w[-1] = .5
    update = (n.parts[k:] - u.parts[k:]) * w
    score = u.logits[k:] + update.sum(2)
    score = score - score.mean(1, keepdim=True)
    values = Readout(torch.cat((u.logits[:k], score)),
                     torch.cat((u.parts[:k], u.parts[k:] + update)))
    return values
