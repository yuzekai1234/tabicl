"""Map the additive terms of one shallow likelihood into a shared row metric.

No fitting here. One calibration and the same evidence are used for the
direct prediction and the ordered support/query geometry. See
docs/rars_value_frame_protocol.md and study_rars_frame_full.py.
"""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_value_write import Head, _scale

CONTROLS = ("sum_only", "contrast", "shuffle", "logarithm", "negative", "change_basis")


# ---- Balanced orthonormal carrier
@lru_cache(maxsize=64)
def walsh(d: int, h: int, device: torch.device, seed: int) -> Tensor:
    """Map coordinates to zero-mean, unit-norm balanced sign patterns."""
    if d < 1 or h < 2 or (h & (h - 1)):
        raise ValueError("Expected positive input width and power-of-two hidden dimension")
    gen = torch.Generator(device=device).manual_seed(seed)
    blocks = []
    remaining = d
    while remaining > 0:
        width = min(h-1, remaining)
        row = 1 + torch.randperm(h-1, generator=gen, device=device)[:width]
        col = torch.randperm(h, generator=gen, device=device)
        codes = row[:, None] & col
        step = 1
        while step < h.bit_length():
            codes = codes ^ (codes >> step)
            step *= 2
        blocks.append((1.-2.*(codes & 1))/h**.5)
        remaining -= width
    return torch.cat(blocks)


# ---- Exact class and group decomposition
def coordinates(
    parts: Tensor, p: Tensor, pi: Tensor, order: Tensor, name: str,
) -> Tensor:
    """Center over classes; an orthogonal split isolates information lost by summation."""
    terms = parts - parts.mean(1, keepdim=True)
    if name == "logarithm":
        log = p.clamp_min(.0001).log() - pi.clamp_min(.0001).log()
        return log - log.mean(1, keepdim=True)
    if name in ("sum_only", "contrast", "shuffle"):
        mean = terms.mean(2, keepdim=True)
        if name == "sum_only":
            terms = mean.expand_as(terms)
        elif name == "contrast":
            terms = terms - mean
        else:
            # Same marginal contrast vectors per half, wrong receiver. Test rows untouched.
            perm = torch.arange(len(terms), device=terms.device)
            gen = torch.Generator(device=terms.device).manual_seed(257)
            for fold in order.tensor_split(2):
                perm[fold] = fold[torch.randperm(len(fold), device=terms.device, generator=gen)]
            terms = mean + (terms - mean)[perm]
    elif name not in ("frame", "negative", "change_basis"):
        raise ValueError(name)
    return terms.flatten(1)


def write_frame(
    head: Head, target: Tensor, p: Tensor, parts: Tensor, order: Tensor, name: str = "frame",
) -> Tensor:
    """Return the additive field. Use the same original-class metric for both native digits."""
    k, c = len(target), p.size(1)
    if k != head.ctx.k or k != len(order) or p.shape != parts.shape[:2]:
        raise ValueError("Misaligned coordinates or receiver budget")
    pi = F.one_hot(target, c).float().mean(0)
    t = coordinates(parts, p, pi, order, name)
    h = head.ctx.hidden[0, :k].float()
    if t.size(1) >= h.size(1):
        raise ValueError("Fixed single-tree recipe must fit the balanced frame")
    seed = 42 if name == "change_basis" else 5119
    frame = walsh(t.size(1), h.size(1), p.device, seed)
    scale = h.norm() / k**.5 / 8.
    message = 2.**.5 * (scale * (_scale(t, p-pi, order) @ frame))
    return -message if name == "negative" else message
