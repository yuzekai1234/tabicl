"""Counterfactual value increments from the label-free prefix and frozen attention maps.

    bash scripts/run_rars_lab.sh counter1 12 counter --source fold1.norm joint
    bash scripts/run_rars_lab.sh signal1 12 signature --source fold1.norm joint
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_basis import deltas, inject
from _rars_lab import View
from _rars_probe import inputs
from _rars_transfer import evidence


# ---- Contrast of pre-attention values
def lift(v: View, z: Tensor, y: Tensor, level: int = 0) -> dict:
    """Use a single atom for each label, and optionally let each row define its own normalization."""
    block = v.pred.tf_icl.blocks[level]
    ln = block.norm1
    x = v.h[0].float()
    labels = v.pred.y_encoder(torch.arange(v.c, device=x.device)[None].float())[0].float()
    pi = torch.bincount(y, minlength=z.shape[1]).float() / v.k
    residual = v.project(z.softmax(-1) - pi)
    hidden = x - x.mean(1, keepdim=True)
    code = labels - labels.mean(1, keepdim=True)
    # The variance for a counterfactual combination H_i + E_c without the R*C*D tensor.
    norm2 = hidden.square().mean(1, keepdim=True)
    s = (norm2 + code.square().mean(1) + (2. / x.shape[1]) * (hidden @ code.T)).clamp_min(0.)
    denom = (s + ln.eps).sqrt()
    scaled = residual / denom
    direction = code * ln.weight.float()
    w = block.attn.in_proj_weight.chunk(3)[2].float()
    def mul(t: Tensor) -> Tensor:
        return F.linear(F.linear(t, w), block.attn.out_proj.weight.float())
    atoms = mul(direction)
    first = scaled @ atoms
    second = mul((scaled.sum(1, keepdim=True) * ln.weight.float()) * hidden)
    center = x[:v.k].mean(0)
    fixed = mul(ln(labels + center).float() - ln(center).float())
    exact = first + second
    return dict(per=exact, center=residual @ fixed, unit=residual @ mul(ln(labels).float()),
                stop=first, linear=residual @ atoms / denom[:v.k].mean(), bare=residual @ atoms / norm2[:v.k].mean().sqrt(),
                norm=residual @ atoms / (norm2 + ln.eps).sqrt())


def _counter(v: View, z: Tensor, y: Tensor) -> dict:
    out = {}
    values = lift(v, z, y)
    values["bridge"] = deltas(v, z, y, "label")[0]
    for k, msg in values.items():
        for a in (.5, 1., 1.5):
            with inject(v, a * msg[None]):
                out[f"{k}_{a}"] = v.forward()
    return out


def _signature(v: View, z: Tensor, y: Tensor) -> dict:
    """Control raw label codes vs transport through a native value map from each layer."""
    out = {}
    first = lift(v, z, y)
    for depth in (0, 1, 3, 6, 9, 10, 11):
        msg = lift(v, z, y, depth)["center"]
        msg *= first["center"][:v.k].norm() / msg[:v.k].norm().clamp_min(.001)
        for loc in ("input", "first", "matched"):
            if loc == "input":
                out[f"{loc}_{depth}"] = v.forward(msg[None])
            else:
                with inject(v, msg[None], after=depth if loc == "matched" else 0):
                    out[f"{loc}_{depth}"] = v.forward()
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare response maps with the same class evidence."""
    bank = inputs(args, idx, data)
    out = Counter()
    for source in args.source:
        for i, v in enumerate(vs):
            z, y = evidence(source, args, idx, data, bank, i, v)
            f = _counter if args.mode == "counter" else _signature
            for key, pred in f(v, z, y).items():
                out[source + "/" + key] += pred[:, v.mapping]
    return out
