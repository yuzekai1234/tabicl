"""Before the first attention operation, render omitted information in native label-effect coordinates.

    bash scripts/run_rars_lab.sh input1 12 lift --source fold1.norm fold1.penalty_6.0
    bash scripts/run_rars_lab.sh input2 12 render --source fold1.norm
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_lab import View
from _rars_probe import inputs
from _rars_transfer import evidence


# ---- Dictionary for the first frozen attention
def render(v: View, y: Tensor, mode: str, offset: float = 1.) -> Tensor:
    """Construct a tiny matrix with one basis vector per output class, no contextual rows."""
    block = v.pred.tf_icl.blocks[0]
    m = block.attn
    states = v.h[0, :v.k].float()
    mu = states.mean(0)
    vocab = torch.arange(v.c, device=mu.device)[None].float()
    encoded = v.pred.y_encoder(vocab)[0].float()
    def project(x: Tensor) -> Tensor:
        z = block.norm1(x)
        return F.linear(F.linear(z, m.in_proj_weight.chunk(3)[2].float()), m.out_proj.weight.float())
    first = project(mu + encoded)
    if mode == "center":
        return first
    if mode == "plain":
        return encoded
    if mode == "blind":
        return project(encoded)
    if mode == "amplify":
        return project(mu + offset * encoded)
    if mode == "scale":
        return project(mu * offset + encoded)
    if mode == "delta":
        return first - project(mu)
    if mode == "local":
        hot = F.one_hot(y, v.c).float()
        means = (hot / hot.sum(0).clamp_min(1)).T @ states
        return project(means + encoded) - project(means)
    if mode == "prototype":
        hot = F.one_hot(y, v.c).float()
        means = (hot / hot.sum(0).clamp_min(1)).T @ states
        return project(means + encoded)
    if mode == "contrast":
        shift = encoded - encoded.mean(0)
        sigma = ((mu - mu.mean()).square().mean() + block.norm1.eps).sqrt()
        return F.linear(F.linear((shift - shift.mean(-1, keepdim=True)) * block.norm1.weight / sigma,
                                 m.in_proj_weight.chunk(3)[2].float()), m.out_proj.weight.float())
    if mode in ("ff", "ff_delta", "ff_reverse"):
        anchor = first + mu
        # No additional support or attention. Position-wise nonlinear maps on C vectors only.
        activation = block._ff_block(block.norm2(anchor))
        if mode == "ff":
            return first + activation
        return activation if mode == "ff_delta" else first - activation
    raise ValueError(mode)


def write(book: Tensor, p: Tensor, y: Tensor) -> Tensor:
    """Probability residuals have zero sum. Common affine terms of the projection cancel."""
    prior = torch.bincount(y, minlength=p.size(1)).float() / len(y)
    return ((p - prior) @ book)[None]


def _render(v: View, z: Tensor, y: Tensor) -> dict:
    out = {}
    p = v.project(z.softmax(1))
    target = v.mapping[y]
    center = render(v, target, "center")
    scale = (center - center.mean(0)).norm()
    for name in ("center", "plain", "blind", "local", "prototype", "contrast", "ff", "ff_delta", "ff_reverse"):
        book = render(v, target, name)
        normed = book * (scale / (book - book.mean(0)).norm().clamp_min(.001))
        for a in (.75, 1.5):
            out[f"{name}_{a}"] = v.forward(a * write(normed, p, target))
    return out


def _lift(v: View, z: Tensor, y: Tensor) -> dict:
    out = {}
    target = v.mapping[y]
    base = render(v, target, "center")
    for beta in (.5, 1., 1.5, 2., 4.):
        p = v.project((z * beta).softmax(1))
        delta = write(base, p, target)
        for a in (.5, .75, 1., 1.5, 2.):
            out[f"p{beta}_{a}"] = v.forward(delta * a)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Inspect label direction and scale separately from posterior calibration."""
    bank = inputs(args, idx, data)
    out = Counter()
    for source in args.source:
        for i, v in enumerate(vs):
            z, y = evidence(source, args, idx, data, bank, i, v)
            f = _render if args.mode == "render" else _lift
            for key, pred in f(v, z, y).items():
                out[source + "/" + key] += pred[:, v.mapping]
    return out
