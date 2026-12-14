"""Test the marginal value of feature interactions learned from a single Laplace kernel.

    bash scripts/run_rars_lab.sh jac1 8 jacobian --source hybrid --args cut1.CE cut1.CEA --panel half1 --evidence hbank1

Only the U labels enter the kernel fit. The same kernel defines a class mass
and an interpolant, both before and after its input gradient covariance update.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_accum import _boxes
from _rars_balance import signal
from _rars_density import _radial
from _rars_energy import terms
from _rars_gain import compare
from _rars_kernel import Field, axis
from _rars_lab import RUNS, View
from _rars_map import center, support
from _rars_probe import inputs
from _rars_quota import prior
from _rars_split import dictionaries
from _rars_tune import calibrate
from tabicl._model._anchor_metric import SupportMap


# ---- A supervised neighborhood from a conditional label function
def _kernel(x: Tensor, y: Tensor, dst: Tensor, c: int, kind: str) -> dict:
    mapping = SupportMap.fit(x, kind)
    fit, query = mapping.apply(x), mapping.apply(dst)
    loc = fit.mean(0)
    scale = fit.std(0).clamp_min(.001)
    u, v = [((w-loc)/scale).clamp(-4, 4)/fit.size(1)**.5 for w in (fit, query)]
    generator = torch.Generator(device=x.device).manual_seed(815)
    use = torch.randperm(len(u), device=u.device, generator=generator)[:3072]
    metric = x.new_ones(u.size(1))
    truth = F.one_hot(y[use], c).float()
    out = {}
    for j in range(3):
        estimator = Field.fit(u[use], truth, metric)
        predict = estimator.apply(v)
        score = torch.stack((predict, (predict.clamp_min(0)+.01/c).log(),
                             2.*torch.asinh(8.*(predict - estimator.mean))), 2)
        out["R"+str(j)] = center(score)
        if j < 2:
            metric = axis(estimator.agop(u[use]), False, .25)
    f = estimator.map
    out["P"] = _radial(f(u, metric), y, f(v, metric), c)
    out["R"] = torch.cat([out["R"+str(j)] for j in range(3)], dim=2)
    return out


def source(data: dict, kind: str) -> dict:
    """Probe strength of a shared-metric kernel and whether a histogram component is still needed."""
    u, y, dst, c, _, _, order, labels, ids = support(data)
    s = _kernel(u, y, dst, c, kind)
    s.update(terms(u, y, dst, c, data["meta"]["seed"], set("GNCEL")))
    s.update(_boxes(u, y, dst, c))
    count = torch.bincount(y, minlength=c)
    patterns = ("R", "P", "RP", "RPF", "RGCF", "RGCPF", "GNCF", "GNCFR", "GNCELB", "GNCELBR", "GCELBRP")
    return {key: calibrate(torch.cat([s[i] for i in key], 2), labels[ids], count, order, adjustment="norm")
            for key in patterns}


# ---- Common-odds write
def simple(v: View, y: Tensor, z: Tensor, t: Tensor, shift: Tensor) -> Tensor:
    """Share one common, norm-calibrated log-density ratio. No auxiliary frame."""
    p, q = [v.project((src-shift).softmax(1)) for src in (z, t)]
    target = v.mapping[y]
    pi = F.one_hot(target, v.c).float().mean(0)
    base, _ = dictionaries(v, target)
    def log(r: Tensor) -> Tensor:
        return r.clamp_min(.0001).log()
    effect = (.5*(p+q)-pi) @ base
    ratio = (.5*(log(p)+log(q))-log(pi)) @ base
    mag = effect[:v.k].norm()/ratio[:v.k].norm().clamp_min(.01)
    return .5*mag.clamp_max(8.)*ratio[None]


def measure(vs: list[View], data: dict, raw: Tensor, z: Tensor, t: Tensor) -> dict:
    """Keep trial, case-control prior and every fit fixed within each pair."""
    labels, ids = data["labels"], data["ids"]
    shift = prior(labels, ids, z.size(1))
    pred = sum(v.forward(simple(v, labels[ids], z, t, shift))[:, v.mapping] for v in vs)
    corr = sum(prior(v.y, ids, v.c)[v.mapping] for v in vs)
    results = compare(data, z, t, corr, raw, {"on": pred})
    return {a: b for a, b in results.items() if a.split("/")[0] in ("mid", "fit", "avg")}


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Calibrate U measurements only on A. Reuse the same external outputs for all probes."""
    bank = inputs(args, idx, data)
    field = source(data, args.source[0])
    torch.save(dict(**field, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    out = {key+"/only": value[len(data["ids"]):] for key, value in field.items()}
    for other in args.args:
        t = signal(other, args, idx, data, bank, vs[0])
        for name, z in field.items():
            for path, val in measure(vs, data, raw, z, t).items():
                out[f"{name}/{other}/{path}"] = val
    return out
