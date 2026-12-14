"""Mechanism controls for first-block value transfer, on matched A and Q representations.

    bash scripts/run_rars_lab.sh sides1 12 roles --source den1.GENCL map1.GDEKTS
    bash scripts/run_rars_lab.sh proj3 12 orientation --source den1.GENCL map1.GDEKTS
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_basis import inject
from _rars_lab import View
from _rars_probe import inputs
from _rars_transfer import evidence


# ---- Controlled dictionaries, before the ICL
def mapping(v: View, y: Tensor, c: int) -> dict[str, Tensor]:
    """Resolve the signal into label and feature contributions in the native value map."""
    k = len(y)
    block = v.pred.tf_icl.blocks[0]
    hot = F.one_hot(y, c).float()
    w = (hot / hot.sum(0).clamp_min(1)).T
    a = block.norm1(v.active.float())[0]
    h = block.norm1(v.h[:, :k].float())[0]
    val = block.attn.in_proj_weight.chunk(3)[2].float()
    def project(z: Tensor) -> Tensor:
        return F.linear(F.linear(z, val), block.attn.out_proj.weight.float())
    vocab = project(w @ (a - a.mean(0)))
    feat = project(w @ (h - h.mean(0)))
    return dict(all=vocab, pure=vocab-feat, feature=feat, raw=w @ (a - a.mean(0)))


def _evaluate(v: View, changes: dict) -> dict:
    result = {}
    for name, value in changes.items():
        with inject(v, value[None]):
            result[name] = v.forward()
    return result


def _orientation(v: View, z: Tensor, y: Tensor) -> dict:
    c, d = z.size(1), v.h.size(-1)
    prototypes = mapping(v, y, c)
    prior = torch.bincount(y, minlength=c).float() / len(y)
    shift = z.softmax(1) - prior
    rs = torch.Generator(device=z.device).manual_seed(196)
    basis = prototypes["all"]
    norm = basis.square().sum().sqrt()
    rot = torch.randperm(d, generator=rs, device=z.device)
    perm = torch.randperm(c, generator=rs, device=z.device)
    metric = torch.randn(c, d, device=z.device, generator=rs)
    metric -= metric.mean(0)
    prototypes.update(scramble=basis[perm], random=metric, rotate=basis[:, rot], negate=-basis)
    changes = {}
    for key, template in prototypes.items():
        for a in (.5, 1., 1.5):
            book = template * (norm / template.norm().clamp_min(1.e-5))
            changes[f"{key}_{a}"] = a * (shift @ book)
    return _evaluate(v, changes)


def _roles(v: View, z: Tensor, y: Tensor) -> dict:
    c = z.size(1)
    pi = torch.bincount(y, minlength=c).float() / len(y)
    p = z.softmax(-1)
    book = mapping(v, y, c)["all"]
    delta = (p - pi) @ book
    k = v.k
    g = torch.Generator(device=z.device).manual_seed(196)
    random = torch.randperm(k, generator=g, device=z.device)
    changes = {}
    for a, b in ((1., 1.), (0., 1.), (1., 0.), (.5, 1.), (1., .5), (1., 1.5), (1., 2.),
                 (.5, .5), (.5, 0.), (0., .5), (.25, 0.), (0., .25), (1.5, 1.)):
        changes[f"s{a}_q{b}"] = torch.cat((a * delta[:k], b * delta[k:]))
    changes["shuffled_A"] = torch.cat((delta[:k][random], delta[k:]))
    changes["mirror_A"] = torch.cat((-delta[:k], delta[k:]))
    changes["prior_Q"] = torch.cat((delta[:k], delta[:k].mean(0).expand(len(z) - k, -1)))
    changes["shuffled_basis"] = (p - pi) @ mapping(v, y[random], c)["all"]
    changes["uniform_A"] = torch.cat(((eye(y, c) - pi) @ book, delta[k:]))
    return _evaluate(v, changes)


def eye(y: Tensor, c: int) -> Tensor:
    """Support labels as the literal coordinates used in the naive write control."""
    return F.one_hot(y, c).float()


def _transforms(v: View, z: Tensor, y: Tensor) -> dict:
    c = z.size(1)
    pi = torch.bincount(y, minlength=c).float() / len(y)
    p = z.softmax(-1)
    book = mapping(v, y, c)["all"]
    out = {}
    for name, t in (("soft", p), ("sqrt", p.sqrt()), ("log", z - z.mean(1, keepdim=True)),
                    ("contrast", (p - pi) / pi.clamp_min(.01).sqrt()), ("hard", eye(z.argmax(1), c)),
                    ("odds", z - pi.clamp_min(.001).log()), ("kl", p * (p / pi.clamp_min(1.e-4)).clamp_min(.001).log())):
        signal = t - t[:v.k].mean(0)
        signal = signal - signal.mean(1, keepdim=True)
        ref = (p[:v.k] - pi).norm()
        normalized = signal * (ref / signal[:v.k].norm().clamp_min(.001))
        for a in (.75, 1.5):
            out[f"{name}_{a}"] = a * (normalized @ book)
    return _evaluate(v, out)


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Controlled source, geometry and strength sweeps on development rows only."""
    modes = {"orientation": _orientation, "roles": _roles, "transforms": _transforms}
    bank = inputs(args, idx, data)
    out = Counter()
    for source in args.source:
        for i, v in enumerate(vs):
            z, y = evidence(source, args, idx, data, bank, i, v)
            for key, pred in modes[args.mode](v, z, y).items():
                out[source + "/" + key] += pred[:, v.mapping]
    return out
