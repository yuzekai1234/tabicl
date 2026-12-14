"""Allocate each native three-column receptive field using the omitted distribution.

    bash scripts/run_rars_lab.sh columns1 4 order --source GNCELBR --args branch1.last+E \
        --panel bins1 --evidence bbank1

The readout coordinates, shift rule, K real IDs and class maps are
computed once. Different feature orders have separate no-write controls.
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_joint_fit import group, solve
from _rars_lab import View
from _rars_law import evidence, separate
from _rars_map import support
from _rars_probe import inputs
from _rars_quota import prior
from _rars_spread import new_view
from tabicl._model._anchor_exact import _screen


# ---- Which feature pairs co-occur in the same native triples?
def chain(graph: Tensor, marginal: Tensor) -> Tensor:
    """Favor high affinity to the last three columns, corresponding to offsets 1, 2 and 3."""
    matrix = graph.cpu().numpy()
    seen = np.zeros(len(matrix), dtype=bool)
    perm = [int(marginal.argmax())]
    seen[perm[0]] = True
    while len(perm) < len(matrix):
        gain = matrix[perm[-3:]].sum(0)
        gain[seen] = -np.inf
        col = int(np.argmax(gain))
        perm.append(col)
        seen[col] = True
    return torch.as_tensor(perm, device=graph.device)


def graph_orders(x: Tensor, y: Tensor, c: int, seed: int) -> dict:
    """Estimate marginal labels, correlation and conditional product responses from U."""
    n, d = x.shape
    generator = torch.Generator(device=x.device).manual_seed(seed+58)
    keep = torch.randperm(n, generator=generator, device=x.device)[:8192]
    z = x[keep]
    z = ((z-z.mean(0))/z.std(0).clamp_min(.001)).clamp(-4, 4)
    corr = z.T @ z/len(z)
    hot = F.one_hot(y[keep], c).float()
    mean = hot.mean(0)
    class_mass = mean.clamp_min(1./len(hot))
    location = (hot.T @ z)/len(z)
    linear = (location.square()/class_mass[:, None]).sum(0)
    variation = torch.zeros_like(corr)
    for i in range(c):
        data = z[y[keep]==i]
        moment = (data.T @ data)/len(z)
        variation += (moment-mean[i]*corr).square()/class_mass[i]
    # The coordinate-wise effect includes conditional variance.
    interaction = variation.sqrt()
    effect = linear+variation.diagonal()
    discrete = _screen(x[keep], hot)
    joint = effect+discrete.clamp_min(0.)
    return {
        "random": torch.randperm(d, generator=generator, device=x.device),
        "score": torch.argsort(joint, descending=True, stable=True),
        "exact": torch.argsort(discrete, descending=True, stable=True),
        "affinity": chain(corr.abs(), joint),
        "diverse": chain(-corr.abs(), joint),
        "anova": chain(interaction, joint),
        "combined": chain(corr.abs()+interaction, joint),
    }


# ---- Same readout for all orders
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Ordering is a separate intervention. Never count its gain as a writing effect."""
    bank = inputs(args, idx, data)
    groups, count, order, y, ids = group(data, args.source[0])
    tree = evidence(args.args[0], args, idx, data, bank, vs[0])
    z, parts = solve(groups, y[ids], count, order, tree, .5, 4., 0.)
    p = (z-prior(y, ids, z.size(1))).softmax(1)
    x, u, sample, c, *_ = support(data)
    orders = graph_orders(x, u, c, data["meta"]["seed"])
    pred, adj = Counter(), 0.
    for v in vs:
        adj = adj+prior(v.y, ids, v.c)[v.mapping]
        for tag, perm in {"old": None, **orders}.items():
            view = v if perm is None else new_view(model, v, sample[:, perm], v.mapping, ids, y)
            mu, res, *_ = separate(view, y[ids], p, parts, order)
            pred[tag+"/off"] += view.forward()[:, v.mapping]
            pred[tag+"/on"] += view.forward(.25*(mu+res)[None])[:, v.mapping]
    out = {}
    for name, logits in pred.items():
        for w in (0, 50, 60):
            out[f"{w}/"+name] = (logits+adj).lerp(z[len(ids):], .01*w)
    return out
