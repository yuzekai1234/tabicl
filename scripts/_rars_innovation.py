"""Does subtracting what raw features or native states already predict improve label transfer?

    bash scripts/run_rars_lab.sh innov1 12 innovation --source fold1.norm map1.GDEKTS

Only H, A and U statistics are used by the projection, never receiver query labels.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_counter2 import render
from _rars_lab import View
from _rars_probe import inputs
from _rars_surface import response
from _rars_transfer import evidence
from tabicl._model._anchor_posterior import Pullback


# ---- Partial out score or label variation from each row's existing context
def residuals(v: View, z: Tensor, y: Tensor, x: Tensor) -> dict:
    c, k = z.shape[1], v.k
    p = z.softmax(1)
    hot = F.one_hot(y, c).float()
    pi = hot.mean(0)
    effect = p - pi
    ref = torch.cat((p[:k], hot), dim=-1)
    out = dict(original=effect)
    for name, h in (("state", v.h[0].float()), ("input", x.float())):
        for ridge in (.1, 1., 10.):
            hat, loo = response(h, ref, ridge)
            a, b = loo.chunk(2, dim=1)
            for label, estimate in (("observed", a), ("true", b)):
                out[f"{name}_{label}_{ridge}"] = effect - estimate
                out[f"{name}_{label}half_{ridge}"] = effect - .5 * estimate
            if ridge == 1.:
                out[name + "_predictable"] = a
                out[name + "_insample"] = effect - hat[:, :c]
                num = (a[:k] * (hot-pi)).sum()
                weight = (num / (a[:k].square().sum()+.01)).clamp(0., 1.)
                out[name + "_confidence"] = effect - weight * a
    return out


def _project(v: View, z: Tensor, y: Tensor, x: Tensor, mode: str) -> dict:
    book = render(v, v.mapping[y], "center")
    arms = {}
    p = z.softmax(1)
    k = len(y)
    if mode == "innovation":
        for key, msg in residuals(v, z, y, x).items():
            arms[key] = v.forward(.75 * (v.project(msg) @ book)[None])
    elif mode in ("bridge", "projection_bridge"):
        h = v.h[0].float()
        projected = v.project(p)
        pi = F.one_hot(v.mapping[y], v.c).float().mean(0)
        op = Pullback.fit(h[:k], projected[:k])
        plain = (projected - pi) @ book
        native = (h - op.center) @ op.read
        new = projected - pi - native
        correction = new @ op.write
        for tag, effect in (("plain", plain), ("orth", new @ book), ("back", correction)):
            for a in (.5, 1., 1.5):
                arms[f"{tag}_{a}"] = v.forward(a * effect[None])
        for i, a in enumerate((.25, .5, .75)):
            arms[f"blend_{i}"] = v.forward((a * plain + (1.-a) * correction)[None])
            arms[f"combined_{i}"] = v.forward((.75 * plain + a * correction)[None])
    return arms


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Return the original class order for every innovation estimator."""
    bank = inputs(args, idx, data)
    out = Counter()
    x = torch.cat((data["x"][data["ids"]], data["query"]))
    for source in args.source:
        for i, v in enumerate(vs):
            z, y = evidence(source, args, idx, data, bank, i, v)
            for key, pred in _project(v, z, y, x, args.mode).items():
                out[source + "/" + key] += pred[:, v.mapping]
    return out
