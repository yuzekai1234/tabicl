"""Bounded target-space embeddings and conditional, energy-limited updates.

Used only in training-panel screens, e.g. study_rars_reg_rei.py --mode link.
No row of the query set is used as a scale or kernel reference.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_rei import Field, fixed
from _rars_value_write import _scale
from tabicl._model._anchor_posterior import Pullback


def _fourier(t: Tensor, width: int = 16) -> Tensor:
    # Quadrature for an RBF in one target dimension. +/- frequencies are conjugate.
    grid = (torch.arange(width, device=t.device).float() + .5) / width
    speed = 2.**.5 * torch.special.erfinv(grid)
    phase = t[:, None] * speed
    return torch.cat((phase.cos(), phase.sin()), 1) / width**.5


def _cdf(t: Tensor, s: float, width: int = 16) -> Tensor:
    thresholds = 2.**.5 * torch.special.erfinv(
        2 * (torch.arange(width, device=t.device).float() + .5) / width - 1.)
    return torch.special.ndtr((t[:, None] - thresholds) / max(.05, s)) / width**.5


def _radial(t: Tensor, limit: float = 1.) -> Tensor:
    return t / (1. + (t / limit).square().sum(1, keepdim=True)).sqrt()


def _lift(
    hidden: Tensor, terms: Tensor, order: Tensor, amp: float, strength: float = 1.,
) -> tuple[Tensor, Tensor, Tensor]:
    """Decompose raw, expected and unexpected coordinates on a single normalized frame."""
    h, k = hidden.float(), len(order)
    scale = amp * h[:k].norm() / k**.5 / 32.**.5
    frame = walsh(terms.size(1), h.size(1), h.device, 5119)
    x, y = torch.empty_like(terms), torch.empty_like(terms)
    for a, b in [(f, f) for f in order.tensor_split(2)] + [(slice(k), slice(k, None))]:
        pb = Pullback.fit(h[a], terms[a], ridge=strength)
        x[b] = terms[b] - pb.offset
        y[b] = (h[b] - pb.center) @ pb.read
    return scale * (x @ frame), scale * ((x-y) @ frame), scale * (_radial(x-y) @ frame)


def real_link(
    hidden: Tensor, z: Tensor, order: Tensor, amp: float, noise: float,
) -> Iterator[tuple[str, Tensor]]:
    """Embed a scalar as a bounded conditional distribution, or a local characteristic function."""
    h, s = hidden.float(), min(2., max(0., noise))
    p = z[:, None]
    scalars = [
        ("z", p),
        ("sat", _radial(p)),
        ("cdf", _cdf(z, s)),
        ("ordinal", _cdf(z, .1)),
        ("kernel", _fourier(z)),
        ("fine", _fourier(3.*z)),
        ("local", _fourier(z / max(.05, s))),
    ]
    for name, scores in scalars:
        all_scores, unexpected, limited = _lift(h, scores, order, 2. * amp)
        yield name, all_scores
        yield name + "_half", .5 * all_scores
        yield name + "_delta", unexpected
        yield name + "_limited", limited
        yield name + "_quarter", .25 * all_scores
        yield name + "_weak", .25 * unexpected


def class_link(h: Tensor, field: Field) -> Iterator[tuple[str, Tensor]]:
    """Bounded coordinate transports, preserving the original vocabulary for coded tasks."""
    t, p, order = field.terms, field.signal, field.order
    yield "iso", fixed(h, field)
    q = p
    scores = t.reshape(len(t), p.size(1), -1)
    summed = scores.sum(2)
    for name, value in (("prob", q), ("soft", _radial(summed)), ("parts", _radial(t)),
                        ("groups", _radial(scores.transpose(1, 2).reshape(-1, p.size(1))).reshape(len(t), -1)),
                        ("logit", summed), ("glued", torch.cat((q, _radial(t)), 1))):
        scaled = fixed(h, Field(value, p, order))
        yield name, scaled
        yield name + "_extra", 1.5 * scaled
        rescaled = _scale(value, p, order)
        raw, update, _ = _lift(h, rescaled, order, 1.)
        yield name + "_res", update
        yield name + "_partial", (raw + update) / 2.
