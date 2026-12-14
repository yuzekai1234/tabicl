"""Measure the role of decodable variation in the direction and the row update.

Use via study_rars_joint_rei.py or study_rars_reg_rei.py with mode deflate.
For each receiving set the initial ridge regressor is held fixed. The second
readout can be derived from the first system by linearity, with no new labels.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_unified import EvidenceField, _inverse, _ridge


def deflate(h: Tensor, field: EvidenceField) -> Iterator[tuple[str, Tensor]]:
    """Contrast an inverse of all coordinates with one of their remaining innovation."""
    t, order = field.scores, field.order
    h, k = h.float(), len(order)
    radius = h[:k].norm().clamp_min(1.e-6) / sqrt(k)
    x = h / radius
    w = walsh(t.size(1), h.size(1), h.device, 5119)
    out = {}
    for src, dst in [(g, g) for g in order.tensor_split(2)] + [(slice(k), slice(k, None))]:
        m, c = x[src].mean(0), t[src].mean(0)
        train = x[src] - m
        target = t[src] - c
        a = _ridge(train, target)
        b = _ridge(train, target-train@a)
        domain = x[dst] - m
        r = t[dst] - c - domain @ a
        for lam in (4, 8):
            choices = {
                "base": (a, r), "residual": (b, r), "common": (a-b, r),
                "mid": ((a+b)*.5, r), "twice": (a+b, r-domain@b),
                "pure": (b, r-domain@b), "exaggerate": (a+b, r), "reverse": (2.*a-b, r),
                "raw": (torch.zeros_like(b), r),
            }
            for name, (link, diff) in choices.items():
                dec = _inverse(link, w, lam)
                key = name + str(lam)
                if key not in out:
                    out[key] = torch.empty_like(h)
                out[key][dst] = diff @ dec
    for name, data in out.items():
        yield name, data * (.5 * field.confidence * radius)
