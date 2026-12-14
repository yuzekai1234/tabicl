"""Probe predictive uncertainty of the entire shallow class likelihood.

    bash scripts/run_rars_lab.sh uncertainty1 4 bayes --panel bins1 --evidence bbank1 \
        --source GNCELBR --args branch1.last+E

Integrate a Laplace approximation to the calibrated posterior over shared
coefficients. The base transformer has no adjustable parameters. A constant
change in output temperature is measured separately from a new field.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor

from _rars_expert import _newton
from _rars_joint_fit import group
from _rars_lab import View
from _rars_law import evidence
from _rars_map import center
from _rars_probe import inputs
from _rars_quota import prior
from _rars_visible import effects


# ---- Covariance of one likelihood
def posterior(x: Tensor, target: Tensor, bias: Tensor, weight: Tensor, test: Tensor) -> tuple:
    """Laplace covariance for the intercepts and all grouped contributions jointly."""
    w = _newton(x, target, bias.expand(len(target), -1), weight, 4.)
    prob = (bias+x @ w).softmax(1)
    delta = x-(x*prob[:, :, None]).sum(1, keepdim=True)
    fisher = delta.flatten(0, 1).T @ (delta*(prob*weight[:, None])[:, :, None]).flatten(0, 1)
    root = torch.linalg.cholesky(fisher.double()+4.*torch.eye(len(w), device=x.device))
    transform = torch.linalg.inv(root.T).float()
    design = test @ transform
    z = center(bias+test @ w)
    distribution = z.softmax(1)
    # For binary logits, both measures reduce to the variance of the log odds.
    c = z.size(1)
    variance = 2.*center(design).square().sum((1, 2), keepdim=False)[:, None]/(c-1)
    mu = (distribution[:, :, None]*design).sum(1)
    energy = (distribution*(design-mu[:, None]).square().sum(2)).sum(1, keepdim=True)
    local = 2.*energy/(1.-distribution.square().sum(1, keepdim=True)).clamp_min(1.e-6)

    def probit(t: Tensor) -> Tensor:
        return (1.+torch.pi*t/8.).rsqrt()

    # A fixed set of antithetic samples. Evaluation rows have no mutual dependence.
    gen = torch.Generator(device=x.device).manual_seed(811)
    eps = torch.randn(len(w), 32, generator=gen, device=x.device)
    random = torch.cat((eps, -eps), 1)
    sample = z[:, :, None]+design @ random
    integrated = center((sample.softmax(1).mean(2)+1.e-9).log())
    return w, dict(base=z, mean=z*probit(variance), local=z*probit(local),
                   half=z*probit(variance*.5), cov=bias+(z-bias)*probit(variance),
                   mix=.5*(z+integrated), integrated=integrated, restore=z/probit(.5*variance.clamp_max(4.)))


def field(blocks: list[Tensor], y: Tensor, count: Tensor, order: Tensor) -> tuple:
    """A single conditional fit for each protected receiving set."""
    c, k = len(count), len(order)
    obs, direct = torch.cat(blocks[:-1], 2), blocks[-1]
    eye = torch.eye(c, device=y.device)-1./c
    widths = [s.size(2) for s in blocks]
    columns = torch.cat([obs.new_full((u,), u**.5) for u in widths[:-1]])
    outputs = {}
    parts = obs.new_empty(len(obs), c, len(widths))
    folds = list(order.tensor_split(2))
    for src, dest in ((folds[0], folds[1]), (folds[1], folds[0]), (order, slice(k, None))):
        hist = torch.bincount(y[src], minlength=c)
        pop = count+hist*(k/len(src))
        weight = (pop/hist.clamp_min(1))[y[src]]
        bias = (pop+1.).log()
        bias = bias-bias.mean()
        scale = obs[src].var(0).mean(0).sqrt().clamp_min(.1)*columns
        mu = obs[src].mean(0)

        def design(idx) -> Tensor:
            return torch.cat((eye.expand(len(obs[idx]), -1, -1), (obs[idx]-mu)/scale, direct[idx]-bias[:, None]), 2)

        test = design(dest)
        w, adjusted = posterior(design(src), y[src], bias, weight/weight.mean(), test)
        values = (test[:, :, c:]*w[c:]).split(widths, 2)
        parts[dest] = torch.stack([v.sum(2) for v in values], -1)
        for name, value in adjusted.items():
            if name not in outputs:
                outputs[name] = obs.new_empty(len(obs), c)
            outputs[name][dest] = value
    return outputs, parts, folds


# ---- Control an output-only temperature separately
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Measure the effect of integrating and using uncertainty at fixed decoder weights."""
    bank = inputs(args, idx, data)
    blocks, count, order, y, ids = group(data, args.source[0])
    tree = evidence(args.args[0], args, idx, data, bank, vs[0])
    zs, parts, folds = field(blocks+[tree], y[ids], count, order)
    corr = prior(y, ids, len(count))
    pred, adj = Counter(), 0.
    for v in vs:
        adj = adj+prior(v.y, ids, v.c)[v.mapping]
        for name, z in zs.items():
            _, _, mean, res, _ = effects(v, y[ids], (z-corr).softmax(1), parts, folds)
            pred[name] += v.forward(.25*(mean+res)[None])[:, v.mapping]
    out = {}
    for key, z in zs.items():
        q = z[len(ids):]
        out[key+"/alone"] = q
        for name, value in (("on", pred[key]), ("off", raw), ("original", pred["base"])):
            for w in (50, 60):
                fused = (value+adj).lerp(q, .01*w)
                out[f"{key}/{w}/"+name] = fused
                if name != "original":
                    for temp in (.9, 1.1):
                        out[f"{key}/{w}/{name}/{temp}"] = fused/temp
    return out
