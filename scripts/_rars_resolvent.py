"""One support geometry with density and regularized interpolation responses.

    bash scripts/run_rars_lab.sh gram1 8 resolvent --source l2 metric rank --args T J
    bash scripts/run_rars_lab.sh gram2 8 primitive --source gram1.metric gram1.l2 --args T

The readout sees two kernel responses on the same U geometry, a direct mean embedding and
a ridge inverse. A-only supervision calibrates both responses on held-out anchors.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_consensus import single
from _rars_counter2 import render, write
from _rars_density import _radial
from _rars_lab import RUNS, View
from _rars_map import center, distance, support
from _rars_probe import inputs
from _rars_transfer import evidence
from _rars_tune import calibrate
from tabicl._model._anchor_metric import SupportMap
from tabicl._model._metric import MetricMemory


# ---- Fixed kernels
def transform(x: Tensor, y: Tensor, q: Tensor, c: int, seed: int, mode: str) -> tuple:
    """Fit one data-dependent feature map on U, before observing any A labels."""
    if mode in ("metric", "rank"):
        mapper = SupportMap.fit(x, "hybrid")
        a, b = mapper.apply(x), mapper.apply(q)
        if mode == "metric":
            m = MetricMemory.fit(a, y, c, seed, steps=16)
            weights = (m.precision / m.precision.mean().clamp_min(1.e-6)).sqrt()
            raw = [m.bank, ((b - m.mean) / m.scale).clamp(-6, 6)]
            return tuple(u.float()*weights / (a.size(1)**.5) for u in raw)
    else:
        a, b = x, q
    mu, scale = a.mean(0), a.std(0).clamp_min(1.e-5)
    return tuple(((u - mu)/scale).clamp(-4., 4.) / a.size(1)**.5 for u in (a, b))


def kernel(a: Tensor, b: Tensor, mode: str) -> Tensor:
    """Fix the Laplace bandwidth in normalized input units."""
    d2 = distance(a, b)
    if mode == "rbf":
        return (-d2).exp()
    if mode == "rq":
        return (d2+1.).reciprocal()
    return (-d2.sqrt()).exp()


def interpolate(a: Tensor, hot: Tensor, b: Tensor, mode: str, reg: float = .05, limit: int = 3072) -> Tensor:
    """Solve directly on small tasks. On larger ones use a low-rank expansion with shared centers."""
    n = len(a)
    prior = hot.mean(0)
    if n <= limit:
        nodes = a
        lhs = kernel(nodes, nodes, mode)
        lhs.fill_diagonal_(1. + reg)
        beta = torch.linalg.solve(lhs, hot - prior)
    else:
        rng = torch.Generator(device=a.device).manual_seed(411)
        nodes = a[torch.randperm(n, device=a.device, generator=rng)[:limit//2]]
        lhs = kernel(nodes, nodes, mode).double()
        lhs.fill_diagonal_(1.)
        lhs *= reg
        rhs = hot.new_zeros((len(nodes), hot.size(1)), dtype=torch.float64)
        for train, labels in zip(a.split(2048), hot.split(2048)):
            g = kernel(train, nodes, mode).double()
            lhs += g.T @ g
            rhs += g.T @ (labels-prior).double()
        lhs.diagonal().add_(.001)
        beta = torch.linalg.solve(lhs, rhs).float()
    return torch.cat([kernel(part, nodes, mode) @ beta for part in b.split(1024)]) + prior


def components(data: dict, names: list[str]) -> dict:
    """Measure the predictive value of inverting the kernel matrix on U."""
    x, y, q, c, _, _, order, labels, ids = support(data)
    hot = F.one_hot(y, c).float()
    counts = hot.sum(0)
    out = {}
    for name in names:
        a, b = transform(x, y, q, c, data["meta"]["seed"], name)
        pred = interpolate(a, hot, b, name)
        scores = torch.stack([center(4*pred), center((pred.clamp_min(0) + .02/c).log())], -1)
        mass = _radial(a, y, b, c)
        uniform = torch.cat((mass, scores), 2)
        out[name] = calibrate(uniform, labels[ids], counts, order, adjustment="norm")
        out[name+"_only"] = calibrate(scores, labels[ids], counts, order, adjustment="norm")
        out[name+"_mass"] = calibrate(mass, labels[ids], counts, order, adjustment="norm")
        out[name+"_terms"] = scores
    return out


# ---- Equal fusion
def compare(vs: list[View], y: Tensor, raw: Tensor, z: Tensor, peer: Tensor) -> dict:
    """Compare a residual consensus without changing prior or late weights."""
    out = Counter()
    belief = (z.softmax(1) + peer.softmax(1))*.5
    delta = z.softmax(1) - peer.softmax(1)
    for v in vs:
        target = v.mapping[y]
        book = render(v, target, "center")
        mean = write(book, v.project(belief), target)
        extra = (v.project(delta) @ book.roll(137, 1))[None]
        out["plain"] += v.forward(.5 * mean)[:, v.mapping]
        out["dual"] += v.forward(.5 * (mean + extra))[:, v.mapping]
    direct = .5*(z+peer)[len(y):]
    results = {}
    for label, logits in {"off": raw, **out}.items():
        results["only/" + label] = logits
        results["half/" + label] = logits.lerp(direct, .5)
        results["two/" + label] = logits.lerp(direct, 2./3.)
    return results


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Use one support-only operator and its posteriors with no outcome-dependent branch."""
    bank = inputs(args, idx, data)
    y = data["labels"][data["ids"]]
    out = {}
    if args.mode == "resolvent":
        signals = components(data, args.source)
        torch.save(dict(**signals, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
                   RUNS / args.name / f"{idx}.pt")
    else:
        signals = {key: evidence(key, args, idx, data, bank, 0, vs[0])[0] for key in args.source}
    for name, z in signals.items():
        if name.endswith("_terms"):
            continue
        out[name + "/alone"] = z[len(y):]
        out[name + "/late"] = .5*(raw + z[len(y):])
        if name.endswith(("_only", "_mass")):
            continue
        for peer in args.args:
            if peer == "self":
                aux = z
            elif "." in peer:
                aux, _ = evidence(peer, args, idx, data, bank, 0, vs[0])
            else:
                aux = single(bank, peer, len(y))
            for tag, val in compare(vs, y, raw, z, aux).items():
                out[f"{name}/{peer}/{tag}"] = val
    return out
