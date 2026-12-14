"""Lift uncertainty of one train-only likelihood, instead of multiplying its mean twice.

    bash scripts/run_rars_lab.sh fisher1 4 fisher --source GNCELBR --args CE --panel half1 --evidence hbank1

Use the ridge Fisher metric in the low-dimensional coefficient space. The
inner products of perturbation features are the linearized covariance kernel
of the log scores under that metric. Nuisance-direction removal is only in
coefficient space and does not imply independence from the predictions.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_channels import project
from _rars_counter2 import render
from _rars_expert import _newton
from _rars_joint_fit import group, observation
from _rars_lab import View
from _rars_map import center
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import rescale, rotate


# ---- A likelihood and its parameter uncertainty
def fit(
    groups: list[Tensor], target: Tensor, cnt: Tensor, order: Tensor, direct: Tensor, ridge: float = 4.,
) -> tuple:
    """Return the mean score and contrasts that the sum in the final predictor removes."""
    k, c = len(order), len(cnt)
    eye = torch.eye(c, device=target.device)-1./c
    a, b = order.tensor_split(2)
    out = direct.new_zeros(len(direct), c)
    widths = [g.size(2) for g in groups]
    obs = torch.cat(groups, 2)
    cols = torch.cat([obs.new_full((n,), n**.5) for n in widths])
    results = {}
    for src, dst in ((a, b), (b, a), (torch.arange(k, device=target.device), slice(k, None))):
        truth = target[src]
        hist = torch.bincount(truth, minlength=c)
        counts = cnt + hist.float()*(k/len(src))
        weight = (counts / hist.clamp_min(1))[truth]
        weight /= weight.mean()
        bias = (counts+1.).log()
        bias -= bias.mean()
        scale = obs[src].var(0).mean(0).sqrt().clamp_min(.1)*cols
        mu = obs[src].mean(0)
        x = torch.cat((eye.expand(len(src), -1, -1), (obs[src]-mu)/scale, direct[src]-bias[:, None]), 2)
        w = _newton(x, truth, bias.expand(len(src), -1), weight, ridge)
        design = torch.cat(((obs[dst]-mu)/scale, direct[dst]-bias[:, None]), 2)
        factor = design*w[c:]
        pieces = torch.stack([t.sum(2) for t in factor.split(widths+[direct.shape[-1]], 2)], 2)
        z = center(bias + eye @ w[:c] + pieces.sum(2))
        out[dst] = z

        prob = (bias + x @ w).softmax(1)
        # Condition on intercepts. Standardize with inverse posterior curvature.
        field = x[:, :, c:]
        delta = field-(field*prob[:, :, None]).sum(1, keepdim=True)
        fisher = delta.flatten(0, 1).T @ (delta*(prob*weight[:, None])[:, :, None]).flatten(0, 1)
        eig, vec = torch.linalg.eigh(fisher.double())
        power = (eig.clamp_min(0.)+ridge).sqrt()
        inverse = ((vec/power) @ vec.T).float()
        vector = ((vec*power) @ vec.T).float() @ w[c:]
        vector = vector/vector.norm().clamp_min(.001)
        kernel = design @ inverse
        residual = kernel-(kernel @ vector)[..., None]*vector
        post = z.softmax(1)
        damp = (post.sqrt()[:, :, None]*(residual-(post[:, :, None]*residual).sum(1, keepdim=True)))
        for key, vals in (("group", pieces), ("details", factor), ("design", design),
                          ("kernel", kernel), ("residual", residual), ("local", damp)):
            if key not in results:
                results[key] = out.new_zeros((*out.shape, vals.shape[2]))
            results[key][dst] = vals
    return out, results


def messages(
    v: View, target: Tensor, p: Tensor, signals: dict, order: Tensor, mode: str,
) -> dict:
    """Compare uncertainty to the point prediction and high-dimensional uncalibrated fields."""
    y = v.mapping[target]
    pi = F.one_hot(y, v.c).float().mean(0)
    base = render(v, y, "center")
    base = base-base.mean(0)
    prob = v.project(p)
    ref = (prob-pi) @ base
    ratio = prob.clamp_min(.0001).log()-pi.clamp_min(.0001).log()
    mean = rescale(ratio @ base, ref, order)
    messages = {"mean": .5*mean}
    for key, pieces in signals.items():
        factors = project(v, pieces, p)
        if key in ("group", "details"):
            factors -= factors.mean(-1, keepdim=True)
        value = rotate(factors, base, mode, 227)
        residual = rescale(value, ref, order)
        for name, u in (("", .25*residual), ("_more", .5*residual),
                        ("_both", .5*mean+.25*residual), ("_weak", .25*(mean+residual))):
            messages[key+name] = u
    return messages


# ---- Identical direct outputs for every approach
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Draw one posterior metric for each receiver protection fold."""
    bank = inputs(args, idx, data)
    channels, counts, order, y, ids = group(data, args.source[0])
    tree = observation(data, bank, vs[0], args.args[0], args, idx)
    z, signals = fit(channels, y[ids], counts, order, tree)
    mode = args.args[1] if len(args.args)>1 else "walsh"
    prior_y = prior(y, ids, z.size(1))
    p = (z-prior_y).softmax(1)
    pred, adj = Counter(), 0.
    for v in vs:
        adj = adj + prior(v.y, ids, v.c)[v.mapping]
        for key, u in messages(v, y[ids], p, signals, order, mode).items():
            pred[key] += v.forward(u[None])[:, v.mapping]
    out = {}
    for key, d in {"off": raw, **pred}.items():
        deep = d+adj
        for weight in (0., .5, .6, .7):
            out[f"{weight}/{key}"] = deep.lerp(z[len(ids):], weight)
    return out
