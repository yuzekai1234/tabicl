"""Marginal covariance as an initial metric for the omitted-label function.

    bash scripts/run_rars_lab.sh whiten1 4 whiten --panel bins1 --evidence bbank1 \
        --source GNCELB GNCEB --args branch1.last+E

Measure if weak but reproducible directions orthogonal to dominant input
variation are lost by featurewise scales. Exact centering and whitening only on U.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_families import compare, heads
from _rars_joint_fit import group, solve
from _rars_kernel import Field, axis
from _rars_lab import View
from _rars_latin import encoding
from _rars_law import evidence
from _rars_map import center, support
from _rars_orbit import design
from _rars_probe import inputs


# ---- Partially whitened Laplace kernel, followed by the same label-dependent updates
def coordinates(x: Tensor, q: Tensor, kind: str, floor: float, exponent: float) -> tuple[Tensor, Tensor]:
    """Leave very wide tables in the marginal metric to bound the eigensolver cost."""
    if kind == "linear":
        mu, scale = x.mean(0), x.std(0).clamp_min(1.e-5)
        a, b = [((t-mu)/scale).clamp(-6, 6) for t in (x, q)]
    else:
        a, b = design(x, q, kind)
    a, b = a-a.mean(0), b-a.mean(0)
    if exponent > 0 and a.size(1) <= 768:
        cov = a.T @ a
        vals, axes = torch.linalg.eigh(cov)
        scale = (vals.clamp_min(0)/vals.mean().clamp_min(1.e-9)+floor).pow(-exponent)
        rot = axes*scale
        a, b = a @ rot, b @ rot
    norm = a.square().sum(1).mean().sqrt().clamp_min(.001)
    return a/norm, b/norm


def path(
    a: Tensor, y: Tensor, b: Tensor, classes: int, noise: float, depth: int, power: float,
) -> list[Tensor]:
    """Regularized real-valued conditional estimate in the transformed system."""
    generator = torch.Generator(device=a.device).manual_seed(815)
    use = torch.randperm(len(a), device=a.device, generator=generator)[:3072]
    truth = F.one_hot(y[use], classes).float()
    metric = a.new_ones(a.size(1))
    terms = []
    for step in range(depth):
        fit = Field.fit(a[use], truth, metric, noise=noise)
        pred = fit.apply(b)
        score = torch.stack((pred, (pred.clamp_min(0)+.01/classes).log(),
                             2.*torch.asinh(8.*(pred-fit.mean))), 2)
        terms.append(center(score))
        if step+1 < depth:
            metric = axis(fit.agop(a[use]), False, power)
    return terms


def candidates(x: Tensor, u: Tensor, query: Tensor, c: int) -> dict:
    """Keep parameter probes interpretable as changes in one conditioning metric."""
    tests = {}
    for name, kind, floor, power in (("ref", "raw", 0., 0.), ("mixed", "mixed", 0., 0.),
                                     ("lin", "linear", .01, .5), ("part", "raw", .01, .25),
                                     ("cov", "raw", .01, .5), ("weak", "raw", .1, .5),
                                     ("mix", "mixed", .01, .25)):
        a, b = coordinates(x, query, kind, floor, power)
        terms = path(a, u, b, c, .05, 5 if name in ("ref", "part") else 3, .25)
        tests[name] = torch.cat(terms[:3], 2)
        if len(terms) > 3:
            tests[name+"_later"] = torch.cat(terms[2:], 2)
        if name == "ref":
            for scale in (.3, 2.):
                tests[f"scale{scale}"] = torch.cat(path(a*scale, u, b*scale, c, .05, 3, .25), 2)
    # Does a single linear/mixed whitening already supply the second-order signal?
    tests["two"] = torch.cat((tests["ref"][:, :, :3], tests["part"][:, :, :3], tests["lin"][:, :, :3]), 2)
    return tests


# ---- Paired readout at fixed K
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare conditional density sources and changes to a single common field."""
    bank = inputs(args, idx, data)
    pattern = "".join(sorted(set("".join(args.source))))
    blocks, count, order, y, ids = group(data, pattern)
    features = dict(zip(pattern, blocks))
    signal = evidence(args.args[0], args, idx, data, bank, vs[0])
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    base = heads(vs, ids)
    out = {}
    x, u, query, c, *_ = support(data)
    for tag, current in candidates(x, u, query, c).items():
        for name in args.source:
            z, m = solve([features[t] for t in name]+[current], y[ids], count, order, signal, .5, 4., 0.)
            for key, value in compare(vs, y, ids, z, m, order, base).items():
                out[name+"/"+tag+"/"+key] = value
    return out
