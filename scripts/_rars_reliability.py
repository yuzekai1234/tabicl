"""Out-of-sample residual reliability and finite-support uncertainty.

Screened on internal panels only via study_rars_reg_rei.py --mode reliability.
All smooth factors use recipient-fold statistics, the training risk already
available in the baseline or the incoming row itself.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_kernel_rei import real_field
from _rars_unified import EvidenceField, inject


def attenuation(h: Tensor, delta: Tensor, order: Tensor) -> Iterator[tuple[str, Tensor]]:
    """Use only in-sample residual norms to bound an innovation on unseen rows."""
    k = len(order)
    rms = delta[:k].square().sum(1).mean().sqrt().clamp_min(1.e-9)
    scale = delta.norm(dim=1, keepdim=True) / rms
    for name, w in (("soft", (1. + (scale/2.).square()).rsqrt()),
                    ("clip", 1. / (scale/2.).clamp_min(1.))):
        w[:k] = 1.
        yield name, delta * w
    limit = h[:k].norm().clamp_min(1.e-9) / sqrt(k)
    yield "row", delta / (1. + (delta.norm(dim=1, keepdim=True) / (.1 * limit)).square()).sqrt()


def shrink(h: Tensor, u: Tensor, order: Tensor, amp: float, risk: float) -> Iterator[tuple[str, Tensor]]:
    """Probe smooth reliability without using a task ID, query set or extra model."""
    k = len(order)
    certainty = 1. / (1. + risk**2)
    info = k / (k + h.size(1))
    f = real_field(u, order, 2. * amp, .5)
    for lam in (4, 8):
        d = inject(h, f, lam=lam)
        yield f"original{lam}", d
        yield f"risk{lam}", d * certainty
        yield f"info{lam}", d * sqrt(info)
        yield f"target{lam}", d * sqrt(max(0., 1.-risk**2))
        yield f"wi{lam}", d * sqrt(certainty * info)
        for tag, value in attenuation(h, d, order):
            yield tag + str(lam), value
        for name, factor in (("mid", .5), ("noise", certainty), ("info", info)):
            t = f.scores.clone()
            t[:, 1:] *= factor
            yield f"{name}_kernel{lam}", inject(h, EvidenceField(t, order, f.confidence), lam=lam)
    # Adaptive ridge comparators on H and the inverse are kept separate.
    yield "scale", inject(h, f, lam=4.+4.*(1.-info))
    yield "dof", inject(h, f, lam=4./info)
    yield "vary", inject(h, f, ridge=info)
    yield "trade", inject(h, f, ridge=info, lam=4./info)
