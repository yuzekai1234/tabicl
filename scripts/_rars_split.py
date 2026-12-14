"""Use two native projections to encode agreement and disagreement independently.

    bash scripts/run_rars_lab.sh sep1 8 split --source hist1.GNCELB --args J
    bash scripts/run_rars_lab.sh sep2 8 split --source hist2.GNCELB --panel panel02 --evidence bank2 --args T
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_consensus import single
from _rars_counter2 import render
from _rars_lab import View
from _rars_probe import inputs
from _rars_transfer import evidence


# ---- Native class directions
def orthogonal(a: Tensor, b: Tensor) -> Tensor:
    """Keep the class contrasts in b outside the row space of a."""
    g = a @ a.T
    g.diagonal().add_(.0001*g.diagonal().mean() + 1.e-7)
    return b - (b @ a.T) @ torch.linalg.solve(g, a)


def _center(a: Tensor) -> Tensor:
    return a - a.mean(0)


def dictionaries(v: View, target: Tensor) -> tuple[Tensor, dict]:
    block = v.pred.tf_icl.blocks[0]
    m = block.attn
    weight = m.in_proj_weight.chunk(3)
    base = render(v, target, "center")
    label = render(v, target, "plain")
    h = v.h[0, :v.k].float().mean(0)
    local = block.norm1(h + label)
    value = F.linear(local, weight[2].float())
    d = base.shape[1]
    shift = torch.ones(d, device=base.device)
    shift.reshape(m.num_heads, -1)[::2] *= -1.
    heads = F.linear(value*shift, m.out_proj.weight.float())
    new = {"label": label, "head": heads, "V": value,
           "q": F.linear(local, weight[0].float()), "k": F.linear(local, weight[1].float()),
           "roll": base.roll(137, 1)}
    main = _center(base)
    return main, {key: orthogonal(main, _center(book)) for key, book in new.items()}


def messages(v: View, y: Tensor, z: Tensor, t: Tensor) -> dict:
    """The second update has zero amplitude when the two beliefs coincide."""
    target = v.mapping[y]
    p, q = v.project(z.softmax(1)), v.project(t.softmax(1))
    pi = F.one_hot(target, v.c).float().mean(0)
    carrier, extra = dictionaries(v, target)
    p0 = (.5*(p+q) - pi)
    delta = p0 @ carrier
    out = {"base": delta}
    for key, raw in extra.items():
        guide = raw * (carrier.norm() / raw.norm().clamp_min(.0001))
        x = (p - q) @ guide
        out[key] = delta + x
        out[key + "_neg"] = delta - x
        if key in ("label", "head"):
            out[key + "_half"] = delta + .5*x
            out[key + "_double"] = delta + 2.*x
    mean = (z + t) * .5
    out["root"] = (v.project((.5*mean).softmax(1)) - pi) @ carrier
    out["sharp"] = (v.project((2.*mean).softmax(1)) - pi) @ carrier
    out["log"] = (v.project(mean.softmax(1)) - pi) @ carrier
    confidence = 1. - .5 * (p-q).abs().sum(1, keepdim=True)
    out["weighted"] = confidence * delta
    out["diff"] = (1.-confidence) * delta
    return out


def apply(vs: list[View], y: Tensor, z: Tensor, t: Tensor, raw: Tensor) -> dict:
    """Use the exact same unmodified z, t as the direct read, with identical coefficients."""
    active = Counter()
    for v in vs:
        for key, message in messages(v, y, z, t).items():
            active[key] += v.forward(.5 * message[None])[:, v.mapping]
    late = .5 * (z[len(y):] + t[len(y):])
    result = {}
    for key, deep in {"off": raw, **active}.items():
        result[f"deep/{key}"] = deep
        result[f"half/{key}"] = deep.lerp(late, .5)
        result[f"two/{key}"] = deep.lerp(late, 2./3.)
    return result


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Contrast polarizations before the first attention operation."""
    bank = inputs(args, idx, data)
    z, y = evidence(args.source[0], args, idx, data, bank, 0, vs[0])
    out = {}
    for label in args.args:
        peer = single(bank, label, len(y))
        for tag, decoded in apply(vs, y, z, peer, raw).items():
            out[label + "/" + tag] = decoded
    return out
