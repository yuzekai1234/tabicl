"""Intervene on conditional mass and log-odds after a strong fixed OOF-only output fit.

    bash scripts/run_rars_lab.sh gain1 8 gain --source GNCELB --args cut1.CEA --panel half1 --evidence hbank1
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_divergence import contrasts
from _rars_lab import View
from _rars_post import _fit
from _rars_probe import inputs
from _rars_quota import prior
from _rars_split import dictionaries


# ---- Late read and direct controls
def mixture(data: dict, z: Tensor, t: Tensor) -> dict:
    """Expose both score fields including their common prior to all direct arms."""
    y, ids = data["labels"], data["ids"]
    counts = torch.bincount(y, minlength=z.size(1))
    fields = torch.stack((z, t), 2)
    return dict(avg=(z+t)[len(ids):]*.5, bias=_fit(fields, y[ids], counts, 4., True),
                stable=_fit(fields, y[ids], counts, 32., True))


def compare(data: dict, z: Tensor, t: Tensor, correction: Tensor, raw: Tensor, scores: dict) -> dict:
    """No information about validation accuracy is used for any choice here."""
    late = mixture(data, z, t)
    out = {}
    for key, deep in {"off": raw, **scores}.items():
        d = deep+correction
        out["only/" + key] = d
        out["avg/" + key] = d.lerp(late["avg"], .5)
        out["high/" + key] = d.lerp(late["avg"], 2./3.)
        out["fit/" + key] = d.lerp(late["bias"], .6)
        out["mid/" + key] = d.lerp(late["bias"], .5)
        out["stable/" + key] = d.lerp(late["stable"], .6)
    return out


# ---- Alternating disagreement, odds and subpopulation contrast
def change(v: View, y: Tensor, z: Tensor, t: Tensor, shift: Tensor) -> dict:
    """Compare log density ratio to its bounded probability version at equal support energy."""
    target = v.mapping[y]
    pi = F.one_hot(target, v.c).float().mean(0)
    base, extra = dictionaries(v, target)
    orth = extra["V"]
    orth = orth * (base.norm()/orth.norm().clamp_min(.01))
    p, q = [v.project((src-shift).softmax(1)) for src in (z, t)]
    components = contrasts(p, q, pi, len(y))
    anchor = components["mean"] @ base
    size = anchor[:v.k].norm()
    d = q - p
    polar = d @ orth
    def log(a: Tensor) -> Tensor:
        return a.clamp_min(.0001).log()
    def unit(message: Tensor, scale: Tensor) -> Tensor:
        return message * (scale / message[:v.k].norm().clamp_min(.001)).clamp_max(8.)
    out = {"mean": anchor, "pair": anchor+polar}
    level = polar[:v.k].norm()
    logdiff = unit((log(q) - log(p)) @ orth, level)
    out["diff"] = polar
    out["disagree"] = logdiff
    for tag in ("bayes", "common", "hell"):
        signal = unit(components[tag] @ base, size)
        out[tag] = signal
        out[tag + "_both"] = signal+polar
        out[tag + "_cross"] = signal+logdiff
        out[tag + "_more"] = signal+2.*polar
        out[tag + "_delta"] = .5*signal+polar
        out[tag + "_divide"] = .5*(signal+polar)
        out[tag + "_prior"] = signal-anchor+polar
        out[tag + "_multi"] = signal+polar+unit((components[tag] @ orth), size)*.5
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Separate evidence projection from the final OOF scaling."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    labels, ids = data["labels"], data["ids"]
    shift = prior(labels, ids, z.size(1))
    scores, correction = Counter(), 0.
    for v in vs:
        correction = correction + prior(v.y, ids, v.c)[v.mapping]
        for name, update in change(v, labels[ids], z, t, shift).items():
            scores[name] += v.forward(.5*update[None])[:, v.mapping]
    return compare(data, z, t, correction, raw, scores)
