"""Consensus-and-disagreement value transport, with identical direct evidence on both sides.

    bash scripts/run_rars_lab.sh con1 8 consensus --source hist1.GNCELB --args J T C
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
from _rars_transfer import evidence


# ---- Separate the agreement vector and a second modality
def intervene(v: View, y: Tensor, logp: Tensor, logq: Tensor) -> dict:
    """The centered arithmetic posterior is the barycenter under forward KL."""
    target = v.mapping[y]
    book = render(v, target, "center")
    freq = F.one_hot(target, v.c).float().mean(0)
    p = v.project(logp.softmax(1))
    q = v.project(logq.softmax(1))
    center = (.5 * (p + q) - freq) @ book
    other = (p - q) @ book
    log = (v.project((.5*(logp + logq)).softmax(1)) - freq) @ book
    out = {}
    for strength in (.25, .5, .75):
        for name, msg in (("mean", center), ("log", log),
                          ("dc", center + other.roll(137, dims=1)),
                          ("dual", center + .5 * other + other.roll(137, dims=1))):
            out[f"{name}{strength}"] = v.forward(strength*msg[None])
    return out


def compare(read: dict, raw: Tensor, direct: Tensor, coded: bool) -> dict:
    """Fixed total deep weight. Keep the same data and coefficient for every candidate."""
    out = {"alone": direct}
    for label, deep in {"off": raw, **read}.items():
        out[f"only/{label}"] = deep
        out[f"half/{label}"] = deep.lerp(direct, .5)
        out[f"two/{label}"] = deep.lerp(direct, 2./3.)
        if label in ("off", "mean0.5", "mean0.75", "dc0.5"):
            for w in (.3, .4, .6, .7, .8):
                out[f"log{w}/{label}"] = deep.lerp(direct, w)
                out[f"prob{w}/{label}"] = (deep.softmax(1).lerp(direct.softmax(1), w)).clamp_min(1.e-12).log()
            out[f"native/{label}"] = deep.lerp(direct, .75 if coded else .5)
    return out


def single(bank: dict, key: str, k: int) -> Tensor:
    """Alternative peer experts for ablation. Lowercase external names use U only."""
    if key == "J":
        return bank["joint"]
    if key in ("T", "E"):
        col = int(key == "E")
        return torch.cat((bank["u"][:k, :, col], bank["full"][:, :, col]))
    if key in ("C", "F"):
        return bank["u"][:, :, int(key == "F")]
    raise ValueError(key)


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Preserve the original code and class evidence throughout."""
    bank = inputs(args, idx, data)
    z, y = evidence(args.source[0], args, idx, data, bank, 0, vs[0])
    k = len(y)
    result = {}
    for label in args.args:
        z2 = single(bank, label, k)
        pred = Counter()
        for v in vs:
            for name, val in intervene(v, y, z, z2).items():
                pred[name] += val[:, v.mapping]
        direct = (z[k:] + z2[k:]) * .5
        for key, val in compare(pred, raw, direct, len(vs) > 1).items():
            result[label + "/" + key] = val
    return result
