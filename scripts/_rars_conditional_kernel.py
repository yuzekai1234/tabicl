"""Add conditional kernel coordinates before the frozen ICL, without changing its readout.

Use on A800 via study_rars_conditional_kernel.py and study_rars_reg_conditional_kernel.py.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math

import torch
from torch import Tensor

import _rars_rei_recipe as recipe
from _rars_neighborhood import _continuous, _discrete, _map
from _rars_unified import EvidenceField
from study_rars_value import phase


# ---- Condition a fixed finite feature map on U only
MAIN = ("conditional", "explained", "prior")
MODES = ("old", *MAIN, "flat", "shuffle", "zero", "equal")
DIRECTIONS = 32


def features(x: Tensor, q: Tensor) -> tuple[Tensor, Tensor]:
    """Project training points and receivers on a common, fixed set of frequencies."""
    if x.ndim != 2 or x.size(1) != q.size(1) or len(x) == 0:
        raise ValueError("Missing training geometry")
    x, q = x.double(), q.double()
    center = x.mean(0)
    scale = x.var(0, correction=0).sum().clamp_min(1.e-14).sqrt()
    rng = torch.Generator(device=x.device).manual_seed(81392)
    basis = torch.randn(x.size(1), DIRECTIONS, dtype=x.dtype, device=x.device, generator=rng)
    cols = []
    for block in (x, q):
        angles = (block-center) @ basis/scale
        cols.append(torch.cat((angles.cos(), angles.sin()), 1)/math.sqrt(DIRECTIONS))
    mean = cols[0].mean(0)
    return cols[0]-mean, cols[1]-mean


def decompose(x: Tensor, q: Tensor, bills: dict) -> dict[str, Tensor]:
    """Split the feature Gram matrix at the recipients into complementary positive terms."""
    with phase(bills, "spectrum"):
        vals, vec = torch.linalg.eigh(x.T @ x)
        posterior = (1.+vals.clamp_min(0.)).reciprocal()
    result = {"prior": q.float()}
    for name, power in (("conditional", posterior), ("explained", 1.-posterior)):
        with phase(bills, name):
            result[name] = (q @ ((vec*power.sqrt()) @ vec.T)).float()
    return result


def kernel(x: Tensor, y: Tensor, q: Tensor, c: int, seed: int, work: dict) -> dict[str, Tensor]:
    """Recover the third stage of each original U metric and a control without its transform."""
    costs = Counter()
    with phase(work, "metric"):
        if c:
            a, b, metric, _ = _discrete(x, y, q, c)
        else:
            a, b, metric = _continuous(x, y, q, seed, costs)
    work["metric"]["triangular"] = costs["triangular"]
    with phase(work, "map"):
        fit, dest = features(_map(a, metric), _map(b, metric))
    result = decompose(fit, dest, work)
    flat = {}
    with phase(flat, "map"):
        fit, dest = features(a, b)
    result["flat"] = decompose(fit, dest, flat)["conditional"]
    work.update({"flat_"+key: item for key, item in flat.items()})
    return result


# ---- Keep original coordinates first and the identical Walsh prefix
def _amount(block: Tensor) -> Tensor:
    return (block-block.mean(0)).norm()


def augment(field: EvidenceField, extra: dict[str, Tensor], mode: str) -> EvidenceField:
    """Only reference observations determine the scale of a receiver."""
    if mode == "old":
        return field
    if mode not in MODES:
        raise ValueError("Invalid kernel intervention")
    t, order = field.scores, field.order
    k = len(order)
    phi = extra.get(mode, extra["conditional"])
    if phi.shape != (len(t), 2*DIRECTIONS):
        raise ValueError("Invalid receiver coordinates")
    if mode == "zero":
        phi = torch.zeros_like(phi)
    if mode == "shuffle":
        phi = recipe._permute(order, phi)
    right = torch.empty_like(phi)
    for ref, dest in [(g, g) for g in order.tensor_split(2)]+[(slice(k), slice(k, None))]:
        gain = .5*_amount(t[ref])/_amount(phi[ref]).clamp_min(.001)
        right[dest] = phi[dest]*gain
    return replace(field, scores=torch.cat((t, right), 1))


def equalize(order: Tensor, old: Tensor, new: Tensor) -> Tensor:
    """Keep the two fold displacement energies unchanged. Use support totals for query scaling."""
    k = len(order)
    target = torch.empty_like(new)
    for ref, dest in [(g, g) for g in order.tensor_split(2)]+[(slice(k), slice(k, None))]:
        target[dest] = new[dest]*(old[ref].norm()/new[ref].norm().clamp_min(1.e-8))
    return target


def displacements(hidden: Tensor, field: EvidenceField, extra: dict, lam: float, info: dict) -> dict:
    """Record the work actually executed on the conditional and placebo evidence."""
    deltas, bills = {}, {}
    for mode in MODES:
        with phase(bills, mode):
            if mode == "equal":
                d = equalize(field.order, deltas["old"], deltas["conditional"])
            else:
                d = recipe.update(hidden, augment(field, extra, mode), lam=lam)
        deltas[mode] = d
    if not all(z.isfinite().all() for z in deltas.values()):
        raise ValueError("Nonfinite trajectory")
    info.setdefault("writes", []).append(bills)
    info.setdefault("norms", []).append({key: float(val[:len(field.order)].norm()) for key, val in deltas.items()})
    return deltas
