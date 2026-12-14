"""Matched direct-fusion frontiers and causal controls at a fixed row and label assignment.

    bash scripts/run_rars_lab.sh line1 4 curve --panel bins1 --evidence bbank1 --source GNCELBR --args bbank1.CEA

All direct settings use the same late tensor in the off and on calls. The
output contains controls for the scalar predictor and its unpooled coordinates.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_channels import project
from _rars_counter2 import render
from _rars_gain import mixture
from _rars_lab import View
from _rars_post import _fit
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import read, rescale, rotate


# ---- Class likelihood and factor decomposition
def branches(
    v: View, target: Tensor, p: Tensor, q: Tensor, factors: Tensor, widths: list[int], order: Tensor,
) -> dict:
    """Common mass, signed factor effects and identical whole-field placebos."""
    y = v.mapping[target]
    pi = F.one_hot(y, v.c).float().mean(0)
    base = render(v, y, "center")
    base = base-base.mean(0)
    obs = project(v, factors, p)
    groups = torch.stack([u.sum(2) for u in obs.split(widths, 2)], 2)
    a, b = v.project(p), v.project(q)
    def log(t: Tensor) -> Tensor:
        return t.clamp_min(.0001).log()
    ref = (.5*(a+b)-pi) @ base
    main = .5*rescale((.5*(log(a)+log(b))-log(pi)) @ base, ref, order)
    detailed = .25*rescale(rotate(obs, base, "roll", 123), ref, order)
    spread = .25*rescale(rotate(groups, base, "isotropic", 123), ref, order)
    alt = .25*rescale(rotate(groups, base, "isotropic", 817), ref, order)
    common = main + spread
    k = v.k
    generator = torch.Generator(device=y.device).manual_seed(123)
    shuffle = torch.arange(len(common), device=y.device)
    for part in order.tensor_split(2):
        shuffle[part] = part[torch.randperm(len(part), generator=generator, device=y.device)]
    # Do not permute query rows. The placebo cannot use the rest of the query batch.
    left, right = common.clone(), common.clone()
    left[k:] = 0.
    right[:k] = 0.
    random = torch.randn(len(common), common.size(1), generator=generator, device=y.device)
    noise = rescale(random, common, order)
    return dict(main=main, fine=detailed, spread=spread, both=common, other=main+alt,
                shuffled=common[shuffle], support=left, query=right, noise=noise, reverse=-common,
                weak=.5*main+spread, strong=main+2.*spread)


# ---- Equal treatment along the direct and the indirect frontiers
def weights(data: dict, z: Tensor, t: Tensor) -> dict:
    """Every calibration is trained once. Expose single- and multi-score alternatives."""
    k = len(data["ids"])
    outputs = mixture(data, z, t)
    outputs["z"] = z[k:]
    outputs["t"] = t[k:]
    y = data["labels"]
    pair = torch.stack((z, t), 2)
    outputs["no_bias"] = _fit(pair, y[data["ids"]], torch.bincount(y, minlength=z.size(1)), 4., False)
    return outputs


def evaluate(pred: dict, late: dict, adjust: Tensor) -> dict:
    """Weight is the fraction of the shallow score in a logit mixture."""
    out = {}
    for key, x in pred.items():
        deep = x+adjust
        out["deep/"+key] = deep
        for src, score in late.items():
            if key == "off":
                out["alone/"+src] = score
            if src == "bias":
                levels = (25, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90)
            elif key in ("off", "both"):
                levels = (40, 50, 60, 70, 80)
            else:
                continue
            if key not in ("off", "main", "fine", "spread", "both", "other", "weak", "strong") and levels:
                levels = (50, 60)
            for v in levels:
                out[f"{src}/{v}/{key}"] = deep.lerp(score, .01*v)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Hold fixed all labels, support, calibrations, evidence and direct coefficients across pairs."""
    bank = inputs(args, idx, data)
    z, parts, widths, order = read(data, args.source[0])
    t = signal(args.args[0], args, idx, data, bank, vs[0])
    late = weights(data, z, t)
    labels, ids = data["labels"], data["ids"]
    shift = prior(labels, ids, z.size(1))
    p, q = [(s-shift).softmax(1) for s in (z, t)]
    pred, adjust = Counter(), 0.
    for v in vs:
        adjust = adjust + prior(v.y, ids, v.c)[v.mapping]
        opts = branches(v, labels[ids], p, q, parts, widths, order)
        for name, u in opts.items():
            pred[name] += v.forward(u[None])[:, v.mapping]
    return evaluate({"off": raw, **pred}, late, adjust)
