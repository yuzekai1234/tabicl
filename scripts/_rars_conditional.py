"""Subtract conditional agreement already recoverable from the visible context.

    bash scripts/run_rars_lab.sh local1 8 conditional --source GNCELB --args cut1.CEA --panel half1 --evidence hbank1

Use cross-fitted evidence from the *same* half to estimate local smoothness of
the field. Visible labels for a held receiver only come from the other half.
The hidden state geometry is conditional on the original target-aware encoder.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_lab import View
from _rars_map import distance, support
from _rars_probe import inputs
from _rars_quota import prior
from _rars_soft import channels
from _rars_split import dictionaries


# ---- Conditional residuals
def smooth(source: Tensor, query: Tensor, values: Tensor, size: int = 16, own: bool = False) -> Tensor:
    """Normalized local average using a self-tuned radius, optionally masking the receiving row."""
    table = []
    for i, q in enumerate(query.split(512)):
        d = distance(q, source)
        if own:
            d[:, i*512:i*512+len(q)].diagonal().fill_(torch.inf)
        val, idx = d.topk(min(len(source)-int(own), size), largest=False)
        weight = torch.softmax(-3.*val/val[:, -1:].clamp_min(.0001), dim=1)
        table.append((weight[:, :, None]*values[idx]).sum(1))
    return torch.cat(table, dim=0)


def separate(z: Tensor, y: Tensor, p: Tensor, order: Tensor) -> tuple:
    """Withhold receiver labels when predicting what the active context can already explain."""
    n = len(y)
    l, r = order.tensor_split(2)
    observed = F.one_hot(y, p.size(1)).float()
    expected, prediction = torch.zeros_like(p), torch.zeros_like(p)
    for fit, dest in ((l, r), (r, l)):
        expected[dest] = smooth(z[fit], z[dest], observed[fit])
        prediction[dest] = smooth(z[dest], z[dest], p[dest], own=True)
    expected[n:], prediction[n:] = smooth(z[:n], z[n:], torch.cat((observed, p[:n]), 1)).chunk(2, 1)
    return expected, prediction


def message(v: View, left: Tensor, right: Tensor, y: Tensor, x: Tensor, order: Tensor) -> dict:
    """Compare subtraction in the same direction with independent presentation of two errors."""
    lab = v.mapping[y]
    mean, delta = (left+right)*.5, right-left
    p = v.project(mean)
    pi = F.one_hot(lab, v.c).float().mean(0)
    base, extra = dictionaries(v, lab)
    guide = extra["V"] * (base.norm()/extra["V"].norm().clamp_min(.01))
    shared = (p-pi) @ base
    contrast = v.project(delta) @ guide
    out = {"mean": shared, "pair": shared+contrast}
    h = v.h[0].float()
    h = F.normalize(h - h[:v.k].mean(0), dim=1)
    for key, design in (("features", x), ("native", h)):
        a, b = separate(design, lab, p, order)
        for t, est in (("visible", a), ("local", b)):
            correction = (est-pi) @ base
            innovation = (p-est) @ guide
            name = key + "_" + t
            out[name+"_half"] = shared-.5*correction
            out[name+"_all"] = shared-correction
            out[name+"_twin"] = shared+innovation
            out[name+"_pair"] = shared+contrast-.5*correction
            out[name+"_other"] = shared+(est-pi) @ guide
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Every output receives the exact same prediction-side fields."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    _, _, _, c, _, x, order, labels, ids = support(data)
    shift = prior(labels, ids, c)
    p, q = [(f-shift).softmax(1) for f in (z, t)]
    scores, correction = Counter(), 0.
    for v in vs:
        correction = correction + prior(v.y, ids, v.c)[v.mapping]
        for name, change in message(v, p, q, labels[ids], x, order).items():
            scores[name] += v.forward(.5*change[None])[:, v.mapping]
    return channels({a: b+correction for a, b in scores.items()}, raw+correction, .5*(z+t)[len(ids):])
