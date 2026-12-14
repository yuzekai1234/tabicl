"""Probe support to query transfer in a fixed augmented inverse.

Used on internal folds only by study_rars_joint_rei.py --args ... information
and study_rars_reg_rei.py --mode information on the A800 deployment.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from _rars_kernel_rei import real_field
from _rars_rei import Field
from _rars_unified import EvidenceField, inject
from _rars_value_write import _scale


# ---- Conditional log-likelihood geometry
def category(h: Tensor, field: Field, p: Tensor) -> Iterator[tuple[str, Tensor]]:
    """Use the Fisher norm of an infinitesimal change of conditional logits."""
    contrast, r, order = field.terms, field.signal, field.order
    z = contrast.reshape(len(contrast), p.size(1), -1)
    for name, point in (("raw", None), ("half", p.sqrt()), ("full", p)):
        if point is None:
            t = contrast
        else:
            a = (point / point.sum(1, keepdim=True)).unsqueeze(2)
            t = ((z - (a * z).sum(1, keepdim=True)) * a.sqrt()).flatten(1)
        s = _scale(t, r, order)
        for tag, y in (("linear", s), ("soft", s / (1. + s.square().sum(1, keepdim=True)).sqrt()),
                       ("shift", torch.cat((s, r), 1)), ("floor", s / s.norm(dim=1, keepdim=True).clamp_min(.5))):
            yield name + "_" + tag, inject(h, EvidenceField(_scale(y, r, order), order))
    # Group co-occurrence vs total confidence, retaining the full vocabulary in either case.
    for name, t in (("signal", r), ("total", z.sum(2)), ("disagreement", (z-z.mean(2, keepdim=True)).flatten(1)),
                    ("center", r.sign() * r.abs().sqrt())):
        yield name, inject(h, EvidenceField(_scale(t, r, order), order))


# ---- Scope and variance under continuous evidence
def scalar(ctx, z: Tensor, read, amp: float) -> Iterator[tuple[str, Tensor]]:
    """Move only the query coordinate between seen-support and full-refit evidence."""
    k, h = len(read.order), ctx.hidden[0]
    refit = torch.as_tensor((read.refit - ctx.view.mean) / ctx.view.scale, device=z.device).float()
    s = torch.as_tensor(read.disagreement / ctx.view.scale, device=z.device).float()
    risk = read.risk / ctx.view.scale
    for name, fraction in (("u", 0.), ("mid", .5), ("n", 1.)):
        score = z if not fraction else torch.cat((z[:k], z[k:].lerp(refit, fraction)))
        values = real_field(score, read.order, 2. * amp, .5)
        d = inject(h, values)
        yield name, d
        yield name + "_more", 1.5 * d
        yield name + "_less", .5 * d
        yield name + "_weak", d / (1. + risk**2)**.5
        d = d.clone()
        d[k:] /= (1. + (s / max(1.e-6, risk)).square()).sqrt()[:, None]
        yield name + "_agree", d
    for name, bound in (("soft", 1.), ("very", 2.), ("wide", 4.)):
        score = z / (1. + (z / bound).square()).sqrt()
        yield name, inject(h, real_field(score, read.order, 2. * amp, .5))
