"""Test the embedding of a weighted empirical distribution of real estimates.

Use through study_rars_reg_rei.py --mode distribution on internal tasks.
A row's coordinate combines only estimates available in its calibration fold.
All outputs reuse the same deployed refit and fixed-fusion controls.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from _rars_links import _fourier
from _rars_unified import EvidenceField, inject


def _moments(z: Tensor, active: Tensor, coeff: Tensor, order: Tensor) -> tuple[Tensor, ...]:
    dev = torch.zeros_like(active, dtype=torch.float32)
    sigma = torch.empty_like(z)
    spectral = torch.empty((len(z), 32), dtype=torch.float32, device=z.device)
    signed = torch.empty_like(dev)
    for src, w in zip((*order.tensor_split(2), slice(len(order), None)), coeff.float(), strict=True):
        a = active[src].float()
        b = a - z[src, None]
        dev[src] = b * w.sqrt()
        signed[src] = a * w.sqrt()
        sigma[src] = dev[src].norm(dim=1)
        phi = _fourier(a.flatten()).reshape(len(a), a.size(1), -1)
        spectral[src] = (phi * w[None, :, None]).sum(1)
    return dev, sigma, spectral, signed


def distributions(
    h: Tensor, z: Tensor, order: Tensor, base: Tensor, weights: Tensor, amp: float,
) -> Iterator[tuple[str, Tensor]]:
    """Use conditional location, scale, centered components or mean kernel feature."""
    parts, s, phi, signed = _moments(z, base, weights, order)
    y = z[:, None]
    raw = _fourier(z)
    both = torch.cat((y, .5*raw), dim=1)
    joined = torch.cat((y, .5*phi), dim=1)
    for name, data in (
        ("point", both), ("mean", joined), ("components", signed), ("components_spectral", torch.cat((signed, .5*phi), 1)),
        ("spread", torch.cat((both, s[:, None]), 1)), ("shape", torch.cat((joined, s[:, None]), 1)),
        ("residuals", torch.cat((both, .5*parts), 1)), ("deviations", torch.cat((joined, parts), 1)),
        ("bounded", torch.cat((both, .5 * parts.tanh()), 1)), ("moments", torch.cat((y, s[:, None]), 1)),
        ("agree", torch.cat((y, (phi - raw)), 1)), ("substitute", torch.cat((y, .5*parts), 1)),
    ):
        for lam in (4, 8):
            field = EvidenceField(data, order, 2.*amp)
            yield name + str(lam), inject(h, field, lam=lam)
