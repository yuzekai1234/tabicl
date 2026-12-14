"""Can a single family of class-conditional kernels replace the evidence catalogue?

    bash scripts/run_rars_lab.sh oval1 8 elliptic --panel half1 --evidence hbank1 --source G GC GNC GCJ NC GW NW GNCW GCQ --args J T
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_balance import signal
from _rars_consensus import single
from _rars_density import _conditional, _radial
from _rars_lab import RUNS, View
from _rars_map import center, distance, support
from _rars_probe import inputs
from _rars_reduce import score
from _rars_tune import calibrate
from tabicl._model._anchor_discriminant import ClassMoments
from tabicl._model._anchor_metric import SupportMap
from tabicl._model._metric import MetricMemory


# ---- Local likelihoods in learned class coordinates
def _smooth(src: Tensor, labels: Tensor, dest: Tensor, model: ClassMoments, cap: int = 8192) -> Tensor:
    """Include global-mean, intermediate and near-point class-conditional log densities."""
    a, b = [((x.double() - model.center) / model.scale).float() for x in (src, dest)]
    estimates = []
    for j, mu in enumerate(model.means.float()):
        filt = model.factor[-1, j].float().T
        train = (a[labels == j][:cap] - mu) @ filt
        test = (b - mu) @ filt
        if not len(train):
            train = mu[None] * 0.
        blocks = []
        offset = .5*model.logdet[-1, j].float()
        for q in test.split(1024):
            d = distance(q, train)
            closest = d.min(1).values
            mean = d.mean(1)
            terms = [-.5 * q.square().sum(1) - offset]
            for h in (.25, 1., 4.):
                logk = torch.logsumexp(-d / (2*h), 1) - d.new_tensor(float(len(train))).log()
                terms.append(logk - offset)
            terms.extend([-(closest + 1.e-5).log(), -(mean + 1.e-5).log()])
            blocks.append(torch.stack(terms, 1))
        estimates.append(torch.cat(blocks))
    return center(center(torch.stack(estimates, 1)).asinh())


def _neighborhood(src: Tensor, y: Tensor, dest: Tensor, c: int, seed: int, steps: int, mode: str) -> Tensor:
    mapping = SupportMap.fit(src, mode)
    memory = MetricMemory.fit(mapping.apply(src), y, c, seed, steps=steps)
    a = memory.bank
    b = ((mapping.apply(dest).float() - memory.mean) / memory.scale).clamp(-6., 6.)
    w = memory.precision.float().clamp_min(1.e-8).sqrt()
    return _radial(a*w, y, b*w, c)


def _profile(data: dict, names: list[str]) -> dict:
    x, y, q, c, _, _, order, labels, ids = support(data)
    seed = data["meta"]["seed"]
    keys = set("".join(names))
    # Class-wise caps should not privilege early rows in the original file.
    shuffle = torch.randperm(len(x), device=x.device, generator=torch.Generator(device=x.device).manual_seed(411))
    parts = {}
    if keys & set("GCV"):
        gaussian = ClassMoments.fit(x, y, c)
        parts["G"] = gaussian.read(q)
        if "C" in keys:
            parts["C"] = _conditional(x[shuffle], y[shuffle], q, gaussian)
        if "V" in keys:
            parts["V"] = _smooth(x[shuffle], y[shuffle], q, gaussian)
        del gaussian
    if keys & set("WH"):
        mapper = SupportMap.fit(x, "normal")
        u, v = mapper.apply(x), mapper.apply(q)
        model = ClassMoments.fit(u, y, c)
        parts["H"] = model.read(v)
        parts["W"] = _smooth(u[shuffle], y[shuffle], v, model)
    for k, (steps, mode) in {"N": (16, "hybrid"), "D": (0, "hybrid"), "Q": (16, "mixed"),
                             "I": (0, "indicator"), "J": (48, "hybrid")}.items():
        if k in keys:
            parts[k] = _neighborhood(x, y, q, c, seed, steps, mode)
    cnt = torch.bincount(y, minlength=c)
    return {n: calibrate(torch.cat([parts[j] for j in n], 2), labels[ids], cnt, order, adjustment="norm")
            for n in names}


# ---- One shared evaluation
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Expose the same G and peer scores in direct and residual arms."""
    bank = inputs(args, idx, data)
    k = len(data["ids"])
    fields = _profile(data, args.source)
    torch.save(dict(**fields, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    out = {}
    for name, z in fields.items():
        out[name + "/base"] = z[k:]
        for label in args.args:
            if label == "self":
                t = z
            elif label in ("C", "J", "T", "E"):
                t = single(bank, label, k)
            else:
                t = signal(label, args, idx, data, bank, vs[0])
            for path, val in score(vs, data, raw, z, t).items():
                out[f"{name}/{label}/{path}"] = val
    return out
