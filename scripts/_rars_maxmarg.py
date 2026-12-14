"""Compare belief projection under the same digit heads, without any final blending.

    bash scripts/run_rars_lab.sh max1 12 maxmarg --source fold1.norm
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_counter2 import render, write
from _rars_labelcode import native_maps
from _rars_lab import View
from _rars_link import route
from _rars_probe import inputs
from _rars_spread import new_view, optimize
from _rars_transfer import evidence


# ---- MAP-preserving projection
def marginal(z: Tensor, m: Tensor, size: int, alpha: float) -> Tensor:
    """Digit marginal using the l_alpha norm. Infinity preserves the unique joint maximizer."""
    ids = m[None].expand(len(z), -1)
    if alpha == float("inf"):
        out = z.new_full((len(z), size), -torch.inf)
        return out.scatter_reduce_(1, ids, z, reduce="amax").softmax(1)
    out = z.new_zeros((len(z), size))
    return (out.scatter_add_(1, ids, (z*alpha).softmax(1)).clamp_min(1.e-30).log() / alpha).softmax(1)


def code_options(z: Tensor, y: Tensor, c: int) -> dict:
    """Choose a fixed initial labeling, then reduce expected digit disagreement on A."""
    p = z[:len(y)].softmax(-1)
    width = int(np.ceil(np.sqrt(c)))
    hot = F.one_hot(y, p.shape[1]).float()
    adj = hot.T @ p
    mass = hot.sum(0)
    scale = torch.outer(mass, mass).clamp_min(1.).sqrt()
    fixed = np.random.default_rng(42).permutation(c)
    overlap = (p.T @ p).cpu().numpy()
    return {"fixed": (fixed, width), "square": (optimize(overlap, fixed, width), width),
            "wide": (optimize(overlap, fixed, 10), 10), "balanced": (optimize((adj/scale).cpu().numpy(), fixed, 10), 10)}


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare fixed vs adapted codes with unchanged row identity and exact two-pass budget."""
    if len(vs) < 2:
        return {}
    bank = inputs(args, idx, data)
    ids = data["ids"]
    labels = data["labels"]
    x = torch.cat((data["x"][ids], data["query"]))
    y = labels[ids]
    out = Counter()
    for source in args.source:
        z, _ = evidence(source, args, idx, data, bank, 0, vs[0])
        for tag, (code, width) in code_options(z, y, z.shape[1]).items():
            prefix = f"{source}/{tag}"
            for old, m in zip(vs, native_maps(vs, code, width)):
                v = new_view(model, old, x, m, ids, labels)
                base = v.forward()
                out[prefix + "/raw"] += base[:, m]
                target = m[y]
                book = render(v, target, "center")
                for scale, power in ((1., 1.), (2., 1.), (1., 2.), (1., float("inf")), (2., float("inf"))):
                    p = marginal(scale * z, m, v.c, power)
                    name = f"{prefix}/{scale}_{power}"
                    for gain in (.75, 1.5):
                        out[f"{name}_pre{gain}"] += v.forward(gain * write(book, p, target))[:, m]
                    with route(v, p.clamp_min(1.e-8).log(), target, {l: 1./3. for l in range(8, 11)}):
                        out[f"{name}_deep"] += v.forward()[:, m]
                    out[f"{name}_alone"] += p.clamp_min(1.e-12).log()[:, m][len(ids):]
                with route(v, z, y, {l: 1./3. for l in range(8, 11)}):
                    out[f"{prefix}/joint"] += v.forward()[:, m]
            out[f"{prefix}/late"] = (out[prefix + "/raw"] + z[len(ids):]) * .5
    return out
