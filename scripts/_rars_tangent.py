"""Compare writing an entire posterior to writing a contrast against the late field.

    bash scripts/run_rars_lab.sh tangent1 8 tangent --source hist1.GNCEL

Every arm uses the same labels, codes, hidden inputs, posterior and output weights.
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
from _rars_spread import old
from _rars_transfer import evidence


# ---- Common evaluation
def score(raw: Tensor, late: Tensor, choices: dict, other: Tensor | None = None) -> dict:
    """Avoid double counting an innovation by direct addition to the late branch."""
    out = {"solo": late}
    for label, z in {"off": raw, **choices}.items():
        out["only/" + label] = z
        out["even/" + label] = .5 * z + .5 * late
        out["third/" + label] = (2*z + late) / 3
        if other is not None:
            out["both/" + label] = .5 * z + .25 * (late + other)
    if other is not None:
        for w in (.15, .25, .35, .5):
            out[f"late_{w}"] = (1.-2*w)*raw + w*(late + other)
    return out


def messages(v: View, a: Tensor, b: Tensor, y: Tensor) -> dict:
    """Two posterior fields and the signed amount one corrects the other."""
    k = v.k
    book = render(v, v.mapping[y], "center")
    hot = F.one_hot(v.mapping[y], v.c).float()
    p = a.softmax(1)
    q = b.softmax(1)
    prior = hot.mean(0)
    early = p - prior
    second = q - prior
    sign = p - q
    d = second[:k]
    scale = (d*early[:k]).sum() / (d.square().sum() + .01)
    orth = early - scale.clamp(0, 2) * second
    out = {}
    for name, msg in (("common", early), ("avg", (early+second)*.5),
                      ("orth", orth), ("diff", sign), ("partial", early - .5 * second)):
        lift = (msg @ book)[None]
        for strength in (.35, .75, 1.5):
            out[f"{name}{strength}"] = v.forward(lift*strength)
    for name, first, right in (("orth", orth, second), ("fromK", early, sign)):
        for weight in (.35, .75):
            a1 = first @ book
            a2 = right @ book
            out[f"{name}_dual{weight}"] = v.forward((weight*(a1 + a2.roll(137, dims=-1)))[None])
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Probe complementarity using the original externally calibrated J for a hard control."""
    bank = inputs(args, idx, data)
    y = data["labels"][data["ids"]]
    old_control = old(vs, data, bank, raw)
    k = len(y)
    u = bank["joint"]
    z, _ = evidence(args.source[0], args, idx, data, bank, 0, vs[0])
    out = {"v2": old_control["v2"], "v2late": old_control["v2late"]}
    for tag in args.args:
        x, t = tag
        pred = Counter()
        for j, v in enumerate(vs):
            def field(key: str) -> Tensor:
                if key == "S":
                    return bank["sparse"][j]["s"]
                return v.project((z if key == "G" else u).softmax(1)).clamp_min(1.e-10).log()
            for name, val in messages(v, field(x), field(t), y).items():
                pred[name] += val[:, v.mapping]
        scores = {"S": old_control["sparse"], "J": u[k:], "G": z[k:]}
        for key, val in score(raw, scores[t], pred, scores[x]).items():
            out[tag + "/" + key] = val
    return out
