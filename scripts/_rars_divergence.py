"""Use the geometry of a posterior simplex and the frozen new-context response.

    bash scripts/run_rars_lab.sh div1 8 divergence --source GNCELB --args cut1.CEA --panel half1 --evidence hbank1
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_lab import View
from _rars_probe import inputs
from _rars_quota import prior
from _rars_soft import channels
from _rars_split import dictionaries


# ---- Probability and information-geometric contrasts
def contrasts(p: Tensor, q: Tensor, pi: Tensor, k: int) -> dict:
    """The prior center and every scaling constant are fixed on A."""
    a = .5*(p+q)
    m = a-pi
    uncertainty = (1.-a.square().sum(1, keepdim=True)).clamp_min(0.)
    floor = pi.clamp_min(1.e-5)
    def log(r: Tensor) -> Tensor:
        return r.clamp_min(.0001).log()
    soft = lambda r: log((r+pi)*.5)
    def angle(r: Tensor) -> Tensor:
        dot = (floor*r).sqrt().sum(1, keepdim=True).clamp(0., 1.-1.e-6)
        phi = torch.acos(dot)
        return (r.sqrt() - floor.sqrt()*dot) * (phi/phi.sin())
    out = {"mean": m, "common": .5*(log(p)+log(q))-log(pi), "hell": a.sqrt()-pi.sqrt(),
           "softlog": soft(a)-log(pi), "bayes": log(a)-log(pi), "asin": angle(a),
           "tangent": m/floor.sqrt(), "relative": m/floor, "entropy": m*uncertainty,
           "certainty": m*(1.-uncertainty), "hard": F.one_hot(a.argmax(1), p.shape[1]).float()-pi,
           "clip": torch.tanh(m*4), "center": a-a[:k].mean(0)}
    return out


def transfer(v: View, y: Tensor, left: Tensor, right: Tensor, shift: Tensor) -> dict:
    """Match the RMS of the complete write over A for every probability transform."""
    p, q = [v.project((t-shift).softmax(1)) for t in (left, right)]
    target = v.mapping[y]
    freq = F.one_hot(target, v.c).float().mean(0)
    base, extra = dictionaries(v, target)
    direction = extra["V"]
    direction *= base.norm()/direction.norm().clamp_min(.001)
    contrast = (q-p) @ direction
    scale = ((.5*(p+q)-freq) @ base)[:v.k].norm()
    out = {}
    for key, signal in contrasts(p, q, freq, v.k).items():
        msg = signal @ base
        scaleup = (scale/msg[:v.k].norm().clamp_min(.01)).clamp_max(8.)
        effect = .5 * scaleup * msg
        out[key] = v.forward(effect[None])
        out[key + "_pair"] = v.forward((effect + .5*contrast)[None])
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Evaluate two matched interpolation weights and the no-blending arm."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    labels, ids = data["labels"], data["ids"]
    shift = prior(labels, ids, z.size(1))
    adjustment = 0.
    scores = Counter()
    for v in vs:
        adjustment = adjustment + prior(v.y, ids, v.c)[v.mapping]
        for key, pred in transfer(v, labels[ids], z, t, shift).items():
            scores[key] += pred[:, v.mapping]
    honest = {key: val + adjustment for key, val in scores.items()}
    return channels(honest, raw + adjustment, .5*(z+t)[len(ids):])
