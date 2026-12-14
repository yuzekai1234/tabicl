"""A single calibrated likelihood over subfamilies, with a centered prior from one partition fit.

    bash scripts/run_rars_lab.sh shared1 8 joint_fit --panel half1 --evidence hbank1 --source GNCELBR --args C CE

Compare one common ridge likelihood with the two-stage read. Penalize coordinates
in units of fold variance and optionally balance the number of axes per family.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_accum import _boxes
from _rars_balance import signal
from _rars_counter2 import render
from _rars_energy import terms
from _rars_expert import _newton
from _rars_lab import View
from _rars_map import center, support
from _rars_probe import inputs
from _rars_quota import prior
from _rars_tangent_kernel import _kernel
from _rars_unpool import rescale, rotate
from _rars_channels import project


# ---- Parent law and kernel log-density updates
def solve(
    groups: list[Tensor],
    y: Tensor,
    cnt: Tensor,
    order: Tensor,
    direct: Tensor,
    power: float,
    penalty: float,
    mass: float,
) -> tuple:
    """Share one regularized optimization across the tree and the data-dependent kernels."""
    k, c = len(order), len(cnt)
    labels = torch.eye(c, device=y.device)-1./c
    a, b = order.tensor_split(2)
    out = direct.new_zeros(len(direct), c)
    widths = [g.size(2) for g in groups]
    parts = direct.new_zeros(len(direct), c, len(widths)+1)
    obs = torch.cat(groups, 2)
    cols = torch.cat([obs.new_full((n,), n**power) for n in widths])
    for fit, dest in ((a, b), (b, a), (torch.arange(k, device=y.device), slice(k, None))):
        truth = y[fit]
        hist = torch.bincount(truth, minlength=c)
        counts = cnt + hist.float()*(k/len(fit))
        weight = (counts / hist.clamp_min(1))[truth]
        weight /= weight.mean()
        prior = (counts+1.).log()
        prior -= prior.mean()
        offset = prior + mass*(direct.mean(-1)-prior)
        scale = obs[fit].var(0).mean(0).sqrt().clamp_min(.1)*cols
        mu = obs[fit].mean(0)
        # The anchor law is itself an adjustable likelihood-ratio coordinate.
        x = torch.cat((labels.expand(len(fit), -1, -1), (obs[fit]-mu)/scale,
                       direct[fit]-prior[:, None]), 2)
        w = _newton(x, truth, offset[fit], weight, penalty)
        factor = (obs[dest]-mu)*(w[c:c+len(cols)]/scale)
        correction = torch.stack([s.sum(2) for s in factor.split(widths, 2)], 2)
        strong = offset[dest] - prior + (direct[dest]-prior[:, None]) @ w[c+len(cols):]
        parts[dest] = torch.cat((correction, strong[:, :, None]), 2)
        out[dest] = center(prior+labels @ w[:c]+parts[dest].sum(2))
    return out, parts


def score(vs: list[View], y: Tensor, ids: Tensor, z: Tensor, parts: Tensor, order: Tensor, raw: Tensor) -> dict:
    """Pass unpooled information and a common score to the same pre-ICL space."""
    pred = Counter()
    shift = prior(y, ids, z.size(1))
    p = (z-shift).softmax(1)
    adjust = 0.
    for v in vs:
        key = v.mapping[y[ids]]
        adjust = adjust + prior(v.y, ids, v.c)[v.mapping]
        g = v.project(p)
        m = project(v, parts, p)
        pi = F.one_hot(key, v.c).float().mean(0)
        base = render(v, key, "center")
        base = base-base.mean(0)
        ref = (g-pi) @ base
        lifted = (g.clamp_min(.0001).log()-pi.clamp_min(.0001).log()) @ base
        mean = rescale(lifted, ref, order)
        summands = m-m.mean(-1, keepdim=True)
        separate = rescale(rotate(summands, base, "walsh", 123), ref, order)
        for name, u in (("mean", .5*mean), ("dis", .25*separate), ("both", .5*mean+.25*separate)):
            pred[name] += v.forward(u[None])[:, v.mapping]
    out = {"alone": z[len(ids):]}
    for name, u in {"off": raw, **pred}.items():
        deep = u+adjust
        out["half/"+name] = deep.lerp(out["alone"], .5)
        out["more/"+name] = deep.lerp(out["alone"], .6)
    return out


# ---- Shared representation
def group(data: dict, pattern: str) -> tuple:
    """Compute the omitted sample moments once for all settings."""
    x, u, q, c, _, _, order, y, ids = support(data)
    stats = terms(x, u, q, c, data["meta"]["seed"], set(pattern))
    if set(pattern)&set("FB"):
        stats.update(_boxes(x, u, q, c))
    if set(pattern)&set("PR"):
        stats.update(_kernel(x, u, q, c, "hybrid"))
    return [stats[s] for s in pattern], torch.bincount(u, minlength=c), order, y, ids


def observation(data: dict, bank: dict, v: View, src: str, args: argparse.Namespace, idx: int) -> Tensor:
    """Use only U probabilities on the support, and the chosen policy for external inputs."""
    k = len(data["ids"])
    if src in ("CE", "C", "E"):
        indices = [0, 1] if src == "CE" else [int(src == "E")]
        return center(torch.cat((bank["u"][:k, :, indices], bank["full"][:, :, indices])))
    return center(signal(src, args, idx, data, bank, v)[:, :, None])


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """All arms use exactly the same shuffling and receiver protection."""
    bank = inputs(args, idx, data)
    channels, count, order, y, ids = group(data, args.source[0])
    out = {}
    for src in args.args:
        tree = observation(data, bank, vs[0], src, args, idx)
        settings = [(0., 24., .5), (0., 24., 1.), (.25, 8., .5), (.5, 4., .5),
                    (.5, 4., 1.), (.5, 4., 0.), (.5, 1., .5)]
        for power, penalty, mass in settings:
            z, parts = solve(channels, y[ids], count, order, tree, power, penalty, mass)
            for tag, val in score(vs, y, ids, z, parts, order, raw).items():
                out[f"{src}/w{power}_r{penalty}_p{mass}/{tag}"] = val
    return out
