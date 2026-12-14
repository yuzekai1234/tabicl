"""Replace separate local and kernel reads by successive views of one conditional kernel.

    bash scripts/run_rars_lab.sh orbit1 4 orbit --panel bins1 --evidence bbank1 \
        --source GNCELB GCB --args CE

Keep a Gaussian class reference and optional empirical partitions. Test the
posterior mean, neighborhood mass, and transformed scores from the same input space.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_accum import _boxes
from _rars_density import _radial
from _rars_energy import terms
from _rars_joint_fit import observation, solve
from _rars_kernel import Field, axis
from _rars_lab import View
from _rars_law import separate
from _rars_map import center, support
from _rars_probe import inputs
from _rars_quota import prior
from tabicl._model._anchor_metric import SupportMap


# ---- A continuous and a mixed representation
def design(x: Tensor, q: Tensor, tag: str) -> tuple[Tensor, Tensor]:
    """Mix threshold and exact membership coordinates for all columns with few levels."""
    fit = SupportMap.fit(x, "hybrid")
    a, b = fit.apply(x), fit.apply(q)
    mu, sd = a.mean(0), a.std(0).clamp_min(.001)
    a, b = [((w-mu)/sd).clamp(-4, 4) for w in (a, b)]
    if tag == "mixed":
        one = SupportMap.fit(x, "indicator")
        def keys(t: Tensor) -> Tensor:
            return (t[:, one.features] == one.markers).float()
        u, v = keys(x), keys(q)
        mass = u.mean(0)
        a, b = [torch.cat((p, (r-mass)*2.), 1) for p, r in ((a, u), (b, v))]
    elif tag == "ranks":
        a, b = [w[:, x.size(1):] for w in (a, b)]
    elif tag != "raw":
        raise ValueError(tag)
    norm = a.square().sum(1).mean().clamp_min(1.e-6).sqrt()
    return a/norm, b/norm


def path(
    x: Tensor, y: Tensor, dst: Tensor, c: int, tag: str, noise: float, power: float,
) -> tuple[Tensor, Tensor]:
    """Predict label contrast and recover empirical mass without a separate learned metric."""
    u, v = design(x, dst, tag)
    use = torch.randperm(len(u), device=u.device, generator=torch.Generator(device=u.device).manual_seed(815))[:3072]
    metric = x.new_ones(u.size(1))
    truth = F.one_hot(y[use], c).float()
    sequence = []
    for step in range(3):
        estimator = Field.fit(u[use], truth, metric, noise=noise)
        predict = estimator.apply(v)
        score = torch.stack((predict, (predict.clamp_min(0)+.01/c).log(),
                             2.*torch.asinh(8.*(predict-estimator.mean))), 2)
        sequence.append(center(score))
        if step < 2:
            metric = axis(estimator.agop(u[use]), False, power)
    f = estimator.map
    return torch.cat(sequence, 2), _radial(f(u, metric), y, f(v, metric), c)


# ---- Matched readout
def paired(
    vs: list[View], y: Tensor, ids: Tensor, z: Tensor, parts: Tensor, order: Tensor, raw: Tensor,
) -> dict:
    """Run one pre-context shift and a grid of matched readout weights."""
    shift = prior(y, ids, z.size(1))
    p = (z-shift).softmax(1)
    adj, write = 0., 0.
    for v in vs:
        adj = adj + prior(v.y, ids, v.c)[v.mapping]
        mu, residual, *_ = separate(v, y[ids], p, parts, order)
        write = write + v.forward(.25*(mu+residual)[None])[:, v.mapping]
    out = {"alone": z[len(ids):]}
    for name, value in (("off", raw), ("on", write)):
        out["deep/"+name] = value+adj
        for w in (50, 60):
            out[str(w)+"/"+name] = (value+adj).lerp(out["alone"], .01*w)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Fit a single score for each source set using only the prescribed support."""
    x, u, q, c, _, _, order, y, ids = support(data)
    bank = inputs(args, idx, data)
    base = terms(x, u, q, c, data["meta"]["seed"], set("".join(args.source)))
    base.update(_boxes(x, u, q, c))
    count = torch.bincount(u, minlength=c)
    tree = observation(data, bank, vs[0], args.args[0], args, idx)
    out = {}
    for tag, noise, power in (("raw", .05, .25), ("ranks", .05, .25), ("mixed", .05, .25),
                              ("mixed", .01, .25), ("mixed", .05, .5)):
        response, mass = path(x, u, q, c, tag, noise, power)
        for labels in args.source:
            components = [base[s] for s in labels]+[response]
            if "N" not in labels:
                components.insert(1, mass)
            z, parts = solve(components, y[ids], count, order, tree, .5, 4., 0.)
            key = f"{labels}_{tag}_{noise}_{power}"
            for name, val in paired(vs, y, ids, z, parts, order, raw).items():
                out[key+"/"+name] = val
    return out
