"""Append the cross-row covariance of the original shallow forest on A800.

    bash scripts/run_rars_functional.sh qcov covariance first
    bash scripts/run_rars_unified.sh rcov1 4 4 1 study_rars_reg_functional.py --mode covariance --tag rcov1

All variants preserve the original mean, endpoints, priors, order and fusion.
See study_rars_covariance.py for the corresponding omitted-row tree responses.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor

from _rars_rei_recipe import SEED, update
from _rars_unified import EvidenceField, inject


BASE = ("off", "old", "cov", "pad", "raw_var", "se", "structure", "separate", "mean", "sign", "reverse")
STATS = ("v_base", "v_tree", "g", "v_added", "v_mean", "norm", "width", "dimension", "rows", "reversal")
SIGN_SEED = 6347


# ---- Statistics from the original training receivers, with no query-row pooling
@dataclass
class Coordinates:
    """Training-fold center and scale for the appended signal and the mean control."""

    variation: Tensor
    mean: Tensor
    trace: Tensor


def _energy(x: Tensor) -> Tensor:
    return (x-x.mean(0)).square().sum()


def _centered(
    t: Tensor, d: Tensor, m: Tensor, source: Tensor | slice, dest: Tensor | slice,
) -> tuple[Tensor, Tensor, Tensor]:
    a, b, c = (_energy(v[source]) for v in (t, d, m))
    gate = (a/(a+b).clamp_min(1.e-15)).sqrt()
    control = (gate.square()*b/c.clamp_min(1.e-15)).sqrt()
    control = torch.where(c > 1.e-15, control, torch.zeros_like(control))
    report = torch.stack([a, b, gate, gate.square()*b, control.square()*c])
    return (d[dest]-d[source].mean(0))*gate, (m[dest]-m[source].mean(0))*control, report


def coordinates(field: EvidenceField, d: Tensor, m: Tensor) -> Coordinates:
    """Apply the same fold rule to both outcomes and both support halves."""
    t, order = field.scores, field.order
    if d.ndim != 2 or m.ndim != 2 or len(t) != len(d) or len(t) != len(m):
        raise ValueError("Incomplete response matrix")
    k = len(order)
    shift, average = torch.empty_like(d), torch.empty_like(m)
    trace = []
    for source, dest in [(v, v) for v in order.tensor_split(2)] + [(slice(k), slice(k, None))]:
        shift[dest], average[dest], record = _centered(t, d, m, source, dest)
        trace.append(record)
    return Coordinates(shift, average, torch.stack(trace))


@torch.no_grad()
def candidates(
    hidden: Tensor,
    field: EvidenceField,
    mean: Tensor,
    variation: Tensor,
    lam: float,
    record: list,
) -> Iterator[tuple[str, Tensor]]:
    """Write the original forest mean or centered per-tree field before the unchanged stack."""
    k = len(field.order)
    with torch.autocast(hidden.device.type, enabled=False):
        t, d, m = field.scores.float(), variation.float(), mean.float()
        extra = coordinates(field, d, m)
        z = extra.variation

        def combined(signal: Tensor) -> Tensor:
            expanded = EvidenceField(torch.cat([t, signal], 1), field.order, field.confidence)
            return update(hidden, expanded, lam=lam)

        locked = update(hidden, field, lam=lam)
        yield "old", locked
        proposed = combined(z)
        yield "cov", proposed
        padded = combined(torch.zeros_like(z))
        yield "pad", padded
        yield "raw_var", combined(d)
        yield "se", combined(d/sqrt(d.size(1)))
        alone = EvidenceField(z, field.order, field.confidence)
        block = inject(hidden, alone, lam=lam, seed=SEED+1)
        yield "structure", block
        yield "separate", locked+block
        yield "mean", combined(extra.mean)
        gen = torch.Generator(device=t.device).manual_seed(SIGN_SEED)
        sign = torch.randint(2, (k, 1), generator=gen, device=t.device).to(z)*2-1
        yield "sign", combined(torch.cat([z[:k]*sign, z[k:]]))
        yield "reverse", combined(torch.cat([-z[:k], z[k:]]))
        stats = extra.trace.double()
        norms = (proposed-locked).norm()/locked.norm().clamp_min(1.e-8)
        metrics = stats.new_tensor([d.size(1), t.size(1), len(d)])
        checks = torch.cat([norms.double().reshape(1), metrics, (sign < 0).double().mean().reshape(1)])
        record.append(torch.cat([stats, checks.expand(3, -1)], 1).cpu())
