"""Predict the part of a calibrated field that the retained rows can already express.

    bash scripts/run_rars_lab.sh projection1 4 innovation_kernel --panel half1 --evidence hbank1 \
        --source GNCELBR --args tree1.last+E

An exact leave-one-out kernel residual for features estimated within a receiver
fold. Label prediction is fitted only on the opposite half. Queries never
explain each other. The direct score and paired controls stay fixed throughout.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_joint_fit import group, solve
from _rars_lab import View
from _rars_law import evidence, separate
from _rars_map import center
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import rescale


# ---- Kernel projection and cross-fitted label effect
def design(x: Tensor, k: int, mode: str) -> Tensor:
    """Compute a linear or nonlinear support feature map of fixed trace."""
    z = x-x[:k].mean(0)
    z = z / z[:k].square().sum(1).mean().clamp_min(1.e-6).sqrt()
    if mode == "harmonic":
        generator = torch.Generator(device=x.device).manual_seed(853)
        a = z @ torch.randn(z.size(1), 128, device=x.device, generator=generator)
        z = torch.cat((a, a.cos(), a.sin()), 1)/256**.5
    return torch.cat((z, torch.ones_like(z[:, :1])), 1)


def predict(x: Tensor, dst: Tensor, values: Tensor, internal: bool) -> Tensor:
    """Use the smaller exact ridge system and delete self-influence analytically."""
    n, d = x.shape
    lam = .1*n/min(n, d)
    if n <= d:
        kernel = x @ x.T
        inv = torch.linalg.inv(kernel+lam*torch.eye(n, device=x.device))
        if internal:
            return values-(inv @ values)/inv.diagonal().clamp_min(.001)[:, None]
        return (dst @ x.T) @ (inv @ values)
    gram = x.T @ x
    solved = torch.linalg.solve(gram+lam*torch.eye(d, device=x.device), x.T)
    fit = dst @ (solved @ values)
    if not internal:
        return fit
    diag = (solved.T*x).sum(1, keepdim=True).clamp(0., .999)
    return (fit-diag*values)/(1.-diag)


def channels(
    x: Tensor, target: Tensor, labels: Tensor, order: Tensor,
) -> tuple[Tensor, Tensor]:
    """Regress the shallow posterior on each protected fold and the true class on its counterpart."""
    k = len(labels)
    a, b = order.tensor_split(2)
    response = F.one_hot(labels, target.size(1)).float()
    learned, forecast = torch.empty_like(target), torch.empty_like(target)
    for domain, other in ((a, b), (b, a)):
        learned[domain] = predict(x[domain], x[domain], target[domain], True)
        val = response[other]
        forecast[domain] = predict(x[other], x[domain], val-val.mean(0), False)
    learned[k:] = predict(x[:k], x[k:], target[:k], False)
    forecast[k:] = predict(x[:k], x[k:], response-response.mean(0), False)
    return learned, forecast


def updates(v: View, target: Tensor, p: Tensor, parts: Tensor, order: Tensor) -> dict:
    """Distinguish adding a high pass from replacing the whole common coordinate by it."""
    y = v.mapping[target]
    mean, residual, _, base, ref = separate(v, target, p, parts, order)
    prob = v.project(p)
    pi = F.one_hot(y, v.c).float().mean(0)
    ratio = center(prob.clamp_min(.0001).log()-pi.clamp_min(.0001).log())
    out = {"baseline": mean+residual, "only": mean}
    for mode in ("linear", "harmonic"):
        h = design(v.h[0].float(), v.k, mode)
        learned, forecast = channels(h, ratio, y, order)
        def encode(z: Tensor) -> Tensor:
            return rescale(z @ base, ref, order)
        first = encode(learned)
        second = encode(forecast)
        detail = encode(ratio-learned)
        for name, delta in (("detail", detail), ("smooth", first), ("extra", mean+detail),
                            ("partial", mean-.5*first), ("present", mean+.5*first),
                            ("label", mean+second), ("erase", mean-second),
                            ("balance", mean-.5*second), ("diff", mean+.5*(first-second))):
            out[mode+"/"+name] = delta+residual
    return out


# ---- One fixed external field
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """A and Q receive matched representations. No output weights are re-estimated."""
    bank = inputs(args, idx, data)
    obs, counts, order, y, ids = group(data, args.source[0])
    tree = evidence(args.args[0], args, idx, data, bank, vs[0])
    z, parts = solve(obs, y[ids], counts, order, tree, .5, 4., 0.)
    p = (z-prior(y, ids, z.size(1))).softmax(1)
    pred, adj = Counter(), 0.
    for v in vs:
        adj = adj+prior(v.y, ids, v.c)[v.mapping]
        for name, delta in updates(v, y[ids], p, parts, order).items():
            pred[name] += v.forward(.25*delta[None])[:, v.mapping]
    out = {}
    for name, logits in {"off": raw, **pred}.items():
        for w in (0, 50, 60):
            out[f"{w}/"+name] = (logits+adj).lerp(z[len(ids):], .01*w)
    return out
