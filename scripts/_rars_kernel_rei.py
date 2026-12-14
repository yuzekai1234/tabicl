"""Bounded geometry of regression evidence before the shared inverse projection.

Called by study_rars_reg_rei.py --mode kernel. Frequencies are fixed quadrature
nodes of a one-dimensional standard normal, independent of row identities.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from _rars_links import _fourier
from _rars_unified import EvidenceField, inject


def real_field(
    z: Tensor, order: Tensor, confidence: float, kernel: float = 1., bandwidth: float = 1.,
    orthogonal: bool = False, only: bool = False,
) -> EvidenceField:
    """Continuous location and Gaussian pairwise similarity from the same scalar."""
    m = _fourier(z / bandwidth)
    scalar = z[:, None]
    if orthogonal:
        k = len(order)
        target = m.clone()
        for a, b in [(g, g) for g in order.tensor_split(2)] + [(slice(k), slice(k, None))]:
            x = scalar[a] - scalar[a].mean()
            slope = (x * m[a]).sum(0, keepdim=True) / x.square().sum().clamp_min(.001)
            target[b] -= scalar[b] * slope
        m = target
    shape = m * kernel
    return EvidenceField(shape if only else torch.cat((scalar, shape), dim=1), order, confidence)


def proposals(h: Tensor, z: Tensor, order: Tensor, amp: float, noise: float) -> Iterator[tuple[str, Tensor]]:
    """One correction on a joint coordinate space, including scalar and kernel removals."""
    for lam in (2, 4, 8):
        for name, kwargs in (
            ("linear", dict(kernel=0.)),
            ("rbf", dict(only=True)),
            ("direct", dict()),
            ("half", dict(kernel=.5)),
            ("double", dict(kernel=2.)),
            ("orth", dict(orthogonal=True)),
        ):
            field = real_field(z, order, 2.*amp, **kwargs)
            yield name + str(lam), inject(h, field, lam=lam)
    for name, value in (("narrow", .5), ("wide", 2.), ("noise", max(.1, noise)),
                        ("uncertain", (1. + noise**2)**.5)):
        field = real_field(z, order, 2.*amp, bandwidth=value)
        yield name, inject(h, field)
    field = real_field(z, order, 2.*amp)
    for abl in ("native", "new", "residual", "both"):
        yield "without_" + abl, inject(h, field, ablate=abl)
