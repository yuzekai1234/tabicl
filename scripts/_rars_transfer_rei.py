"""Learned and a priori directions in a single residual evidence operator.

Usage: study_rars_joint_rei.py or study_rars_reg_rei.py, mode transfer.
The reader and targets do not enter once the cross-fitted field is supplied.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_rei import Field
from _rars_value_write import _scale
from tabicl._model._anchor_posterior import Pullback


def _prepare(h: Tensor, field: Field) -> tuple:
    order, ref = field.order, field.signal
    k = len(order)
    y = _scale(field.terms, ref, order)
    h = h.float()
    radius = h[:k].norm().clamp_min(1.e-6) / sqrt(k)
    frame = walsh(y.size(1), h.size(1), h.device, 5119)
    return y, radius, frame


def _assign(order: Tensor) -> list[tuple]:
    k = len(order)
    return [(g, g) for g in order.tensor_split(2)] + [(slice(k), slice(k, None))]


def transfer(h: Tensor, field: Field) -> Iterator[tuple[str, Tensor]]:
    """Regularize the inverse geometry with a fixed isometry on weakly observed axes."""
    y, radius, frame = _prepare(h, field)
    out = {}
    for src, dst in _assign(field.order):
        pb = Pullback.fit(h[src], y[src])
        a = pb.read * radius
        x = y[dst] - pb.offset
        predicted = (h[dst].float() - pb.center) @ pb.read
        gram = a.T @ a
        d = gram.diagonal()
        g = d.mean().clamp_min(1.e-6)
        gain = radius * (.5 * field.confidence)
        identity = torch.eye(gram.size(0), device=h.device)
        for lam in (2., 8., 32., 128.):
            # The inverse controls the effect on already legible directions.
            mat = gram + (.1 * g + lam) * identity
            joint = a.T + sqrt(lam) * frame
            w = torch.linalg.solve_ex(mat, joint).result
            partial = torch.linalg.solve_ex(mat, gram).result
            arm = str(int(lam))
            for suffix, t in (
                ("delta", x - predicted),
                ("half", x - .5 * predicted),
                ("gate", x - predicted @ partial),
                ("lift", x),
            ):
                key = suffix + arm
                if key not in out:
                    out[key] = torch.empty_like(h, dtype=torch.float32)
                out[key][dst] = (t @ w) * gain
            if lam == 8.:
                for suffix, carrier in (("alone", a.T), ("prior", sqrt(lam) * frame),
                                        ("reversed", a.T - sqrt(lam) * frame)):
                    if suffix not in out:
                        out[suffix] = torch.empty_like(h, dtype=torch.float32)
                    direction = torch.linalg.solve_ex(mat, carrier).result
                    out[suffix][dst] = ((x - predicted) @ direction) * gain
                # Calibrate by the variation of the measured target, never by residual magnitude.
                for key in ("delta8", "gate8"):
                    if key + "_rel" not in out:
                        out[key + "_rel"] = torch.empty_like(h, dtype=torch.float32)
                    rms = (y[src] - pb.offset).norm() / sqrt(len(y[src]))
                    out[key + "_rel"][dst] = out[key][dst] * rms.clamp(max=1.)
    yield from out.items()
