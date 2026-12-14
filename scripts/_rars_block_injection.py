"""Shrink residual directions that vary under delete-one-block measurement.

Use from study_rars_functional.py or study_rars_reg_functional.py with mode
"blocks" on A800, after study_rars_block_reads.py. Only training receivers
determine the correction. Original output scores and fusion rules are immutable.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import torch
from torch import Tensor

import _rars_rei_recipe as recipe
from _rars_evidence_transform import regularize
from _rars_frame_write import walsh
from _rars_unified import EvidenceField, _inverse, _ridge
from _rars_value_fit import Measurements, Readout, estimate, importance
from study_rars_value import phase


BASE = ("old", "matrix", "isotropic", "diagonal", "permuted", "scalar", "length",
        "query", "support", "bag", "half", "extrapolate")
STATS = ("rows", "width", "v_base", "v_blocks", "scalar", "energy", "normal", "objective",
         "adapt_matmul", "adapt_solve", "matrix_matmul", "matrix_solve")
SHIFTS = {"bag": 1., "half": .5, "extrapolate": -.5}


@dataclass
class Blocks:
    """The U-only anchor, three paired measurements, and additional projection costs."""

    anchor: Tensor
    values: Tensor
    cost: dict


# ---- Reapply the same calibrated linear maps. No receiver or query chooses its own scale.
def _flatten(x: Tensor) -> Tensor:
    return (x-x.mean(1, keepdim=True)).flatten(1)


@torch.no_grad()
def categorical(
    full: Tensor,
    y: Tensor,
    u: Tensor,
    score: Readout,
    field: EvidenceField,
    design: list[Measurements],
    blocks: list[Tensor],
) -> Blocks:
    """Apply the three existing fold calibrations to the new in-fold coordinates."""
    k, c = len(y), score.logits.size(1)
    order = field.order
    if len(blocks) != len(design[0]) or any(t.shape != (3, *old.shape)
                                            for t, old in zip(blocks, design[0], strict=True)):
        raise ValueError("Coordinate order or size changed")
    anchor = field.scores.clone()
    values = anchor.new_empty((3, *anchor.shape))
    measured = {}
    with phase(measured, "adapt"):
        active, other, whole = [regularize(part, "base_root") for part in design]
        data = [regularize([obs[j].to(y.device) for obs in blocks], "base_root") for j in range(3)]
        hist = torch.bincount(u, minlength=c)
        posterior = (score.logits-recipe.prior(full, y, c)).softmax(1)
        pi = torch.bincount(y, minlength=c).float()/k
        a, b = order.tensor_split(2)
        for fit, ref, recv in ((b, a, a), (a, b, b), (order, slice(k), slice(k, None))):
            labels = y[fit]
            pop = hist+torch.bincount(labels, minlength=c)*(k/len(fit))
            weight = torch.cat((.5*importance(labels, pop), .5*importance(u, pop)))
            source = [torch.cat((v[fit], t)) for v, t in zip(active, other, strict=True)]
            dest = []
            for col, (part, final) in enumerate(zip(active, whole, strict=True)):
                tests = [part[recv]]
                if isinstance(recv, slice):
                    tests.insert(0, .5*(part[recv]+final))
                dest.append(torch.cat(tests+[m[col][recv] for m in data]))
            _, encoded = estimate(source, torch.cat((labels, u)), pop, dest, 4., weight)
            if isinstance(recv, slice):
                original, baseline, *trials = encoded.chunk(5)
            else:
                original, *trials = encoded.chunk(4)
                baseline = original
            torch.testing.assert_close(original, score.parts[recv], rtol=1.e-5, atol=1.e-5)
            scale = ((posterior[ref]-pi).norm()/_flatten(score.parts[ref]).norm().clamp_min(.001)).clamp_max(100.)
            torch.testing.assert_close(_flatten(original)*scale, field.scores[recv], rtol=1.e-5, atol=1.e-5)
            if isinstance(recv, slice):
                anchor[recv] = _flatten(baseline)*scale
            for j, part in enumerate(trials):
                values[j, recv] = _flatten(part)*scale
    return Blocks(anchor, values, measured["adapt"])


@torch.no_grad()
def continuous(
    mean: float, scale: float, field: EvidenceField, weights: Tensor, basis: Tensor, blocks: Tensor,
) -> Blocks:
    """Retain the original target coordinate, weights and nonlinear transform."""
    if blocks.shape != (3, *basis.shape) or weights.shape != (3, basis.size(1)) or scale <= 0.:
        raise ValueError("Different continuous measurement layout")
    k = len(field.order)
    values = []
    measured = {}
    with phase(measured, "adapt"):
        for x in blocks.to(basis.device):
            pred = x.new_empty(len(x))
            for recv, weight in zip((*field.order.tensor_split(2), slice(k, None)), weights, strict=True):
                pred[recv] = x[recv]@weight
            z = ((pred-mean)/scale).float()
            values.append(recipe.real_field(z, field.order, field.confidence, recipe.KERNEL).scores)
    return Blocks(field.scores, torch.stack(values), measured["adapt"])


# ---- Reproducible directions under the shared matrix correction
def _scatter(scores: Tensor, samples: Tensor) -> tuple[Tensor, Tensor]:
    if scores.ndim != 2 or not len(scores) or samples.shape != (3, *scores.shape):
        raise ValueError("Expected three measurements of identical width")
    z = scores.double()
    z = z-z.mean(0)
    b = samples.double()
    b = b-b.mean(0, keepdim=True)
    b = (b-b.mean(1, keepdim=True)).flatten(0, 1)
    return z.T@z, (2./3.)*(b.T@b)


def _filter(s: Tensor, c: Tensor) -> Tensor:
    width = len(s)
    eye = torch.eye(width, device=s.device, dtype=s.dtype)
    strength = s.trace()/width
    if strength <= 0.:
        return eye
    return eye-torch.linalg.solve(s+c+strength*eye, c)


def _quality(s: Tensor, c: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    # Compare the value with leaving all components unaltered.
    p = len(s)
    eye = torch.eye(p, device=s.device, dtype=s.dtype)
    r = b-eye
    normal = (s+s.trace()/p*eye)@r + c@b
    penalty = (r*((s+s.trace()/p*eye)@r)).sum()+(b*(c@b)).sum()
    error = normal.norm()/(s.norm()+c.norm()).clamp_min(1.e-30)
    error = torch.where(s.trace() > 0., error, error.new_zeros(()))
    return error, penalty/c.trace().clamp_min(1.e-30)


@torch.no_grad()
def candidates(
    hidden: Tensor, field: EvidenceField, blocks: Blocks, lam: float, record: list[Tensor],
) -> list[tuple[str, Tensor]]:
    """Apply the stability intervention to each receiver group before native injection."""
    if (blocks.anchor.shape != field.scores.shape or blocks.values.shape != (3, *field.scores.shape)
            or not torch.isfinite(blocks.values).all() or lam <= 0.):
        raise ValueError("Missing aligned block estimates")
    with torch.autocast(hidden.device.type, enabled=False):
        h, t, order = hidden.float(), field.scores.float(), field.order
        k, p = len(order), t.size(1)
        radius = h[:k].norm().clamp_min(1.e-6)/sqrt(k)
        x = h/radius
        w = walsh(p, x.size(1), h.device, recipe.SEED)
        rng = torch.Generator(device=t.device).manual_seed(2513)
        perm = torch.randperm(p, generator=rng, device=t.device)
        result = {name: torch.empty_like(h) for name in BASE if name not in SHIFTS}
        summary = []
        for ref, dest in [(g, g) for g in order.tensor_split(2)]+[(slice(k), slice(k, None))]:
            center, offset = x[ref].mean(0), t[ref].mean(0)
            native = _ridge(x[ref]-center, t[ref]-offset)
            r = t[dest]-offset-(x[dest]-center)@native
            b = _inverse(native, w, lam)
            original = r@b
            result["old"][dest] = original
            meter = {}
            with phase(meter, "matrix"):
                s, c = _scatter(t[ref], blocks.values[:, ref])
                keep = _filter(s, c)
                # Additional work relative to the unchanged ordinary r@b.
                new = r@keep.float()
            equation, objective = _quality(s, c, keep)
            filtered = new@b
            ratio = torch.where(s.trace() > 0., s.trace()/(s.trace()+c.trace()).clamp_min(1.e-30),
                                s.new_ones(()))
            rr = t[ref]-offset-(x[ref]-center)@native
            energy = (rr@keep.float()).double().norm()/rr.double().norm().clamp_min(1.e-30)
            result["matrix"][dest] = filtered
            result["query"][dest] = filtered if isinstance(dest, slice) else original
            result["support"][dest] = original if isinstance(dest, slice) else filtered
            result["length"][dest] = torch.where(energy > 0., filtered/energy.clamp_min(1.e-30), original)
            result["scalar"][dest] = original*ratio
            iso = torch.eye(p, device=c.device, dtype=c.dtype)*(c.trace()/p)
            for arm, noise in (("isotropic", iso), ("diagonal", c.diagonal().diag()),
                               ("permuted", c[perm][:, perm])):
                result[arm][dest] = (r@_filter(s, noise).float())@b
            cost = meter["matrix"]
            stats = s.new_tensor([len(rr), p, blocks.cost.get("matmul", 0), blocks.cost.get("solve", 0),
                                  cost.get("matmul", 0), cost.get("solve", 0)])
            summary.append(torch.cat((stats[:2], torch.stack((s.trace(), c.trace(), ratio, energy, equation,
                                                               objective)), stats[2:])))
        scale = recipe.STEP*field.confidence*radius
        result = {name: data*scale for name, data in result.items()}
        if not torch.equal(result["old"], recipe.update(hidden, field, lam=lam)):
            raise ValueError("Different original evidence response")
        variation = blocks.values.mean(0)-blocks.anchor
        for name, gain in SHIFTS.items():
            changed = EvidenceField(t+gain*variation, order, field.confidence)
            result[name] = recipe.update(hidden, changed, lam=lam)
        report = torch.stack(summary)
        if (tuple(result) != BASE or not torch.isfinite(report).all() or report[:, 6].max() > 1.e-8
                or report[:, 7].max() > 1.+1.e-8):
            raise ValueError(("Unverified shrinkage", report))
        record.append(report.cpu())
        return list(result.items())
