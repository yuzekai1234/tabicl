"""Evaluate exact folding and preservation of native coordinates before ICL.

Use via study_rars_joint_rei.py or study_rars_reg_rei.py, mode folded.
No setting depends on the task identity or on a benchmark outcome.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_frame_write import walsh
from _rars_unified import EvidenceField, _inverse, _ridge


def _right(a: Tensor, reg: float) -> Tensor:
    gram = a.T @ a
    gram.diagonal().add_(reg)
    return torch.linalg.solve_ex(gram, a.T).result


def _preserve(x: Tensor, d: Tensor) -> Tensor:
    h = x - x.mean(1, keepdim=True)
    y = h + d - d.mean(1, keepdim=True)
    return y * (h.norm(dim=1) / y.norm(dim=1).clamp_min(1.e-8))[:, None] - h


def folded(h: Tensor, field: EvidenceField, lam: float = 4.) -> Iterator[tuple[str, Tensor]]:
    """Vary the direction of the same residual without changing any evidence."""
    h = h.float()
    k, y = len(field.order), field.scores
    radius = h[:k].norm().clamp_min(1.e-6) / sqrt(k)
    x = h / radius
    frame = walsh(y.size(1), x.size(1), h.device, 5119)
    result = {}
    for ref, dest in [(g, g) for g in field.order.tensor_split(2)] + [(slice(k), slice(k, None))]:
        feat, z = x[ref].mean(0), y[ref].mean(0)
        a = _ridge(x[ref] - feat, y[ref] - z)
        r = y[dest] - z - (x[dest] - feat) @ a
        level = .5 * field.confidence

        def add(key: str, d: Tensor) -> None:
            if key not in result:
                result[key] = torch.empty_like(h)
            result[key][dest] = d

        dec = _inverse(a, frame, lam)
        d = (level * r) @ dec
        add("joint", d)
        add("sphere", _preserve(x[dest], d))
        add("gentle", d / (1. + (10. * d.norm(dim=1, keepdim=True)).square()).sqrt())
        add("uncentered", level * ((r + z) @ dec))
        for name, scale in (("tight", .01), ("unit", 1.)):
            # Suppress leakage when a signal is measured again through the old readout.
            w = frame - (frame @ a) @ _right(a, lam * scale)
            w = w / w.norm(dim=1, keepdim=True).clamp_min(1.e-6)
            add("proj_" + name, (level * r) @ _inverse(a, w, lam))
        # Impose the inverse in the actual ambient space instead of the direct sum.
        joint = a + sqrt(lam) * frame.T
        for name, reg in (("pinv", .01), ("stable", .25), ("biased", 1.)):
            b = _right(joint, lam * reg)
            add(name, (level * r) @ b)
        # Treat the random coordinates as an innovation conditional on the native features.
        gram = a.T @ a
        gram.diagonal().add_(lam)
        zhat = torch.linalg.solve_ex(gram, a.T).result
        consistent = frame - (frame @ a) @ zhat
        b = torch.linalg.solve_ex(gram, a.T + sqrt(lam) * consistent).result
        add("shrink", (level * r) @ b)
        # Penalize writing into directions of high versus low native variance.
        cov = (x[ref] - feat).T @ (x[ref] - feat)
        cov = cov / cov.diagonal().mean().clamp_min(1.e-8)
        cov.diagonal().add_(1.)
        axis = torch.linalg.solve_ex(cov, torch.cat((a, frame.T), 1)).result
        for tag, value in (("distant", axis), ("near", torch.cat((a, frame.T), 1) - axis)):
            v, basis = value.T.chunk(2)
            basis = basis / basis.norm(dim=1, keepdim=True).clamp_min(1.e-5)
            add("map_" + tag, (level * r) @ _inverse(a, basis, lam))
            add("both_" + tag, (level * r) @ _inverse(v.T, basis, lam))
    for key, value in result.items():
        yield key, value * radius
