"""Anchor all comparisons to a fixed, strong late predictor on internal queries.

    bash scripts/run_rars_lab.sh pairm1 8 paired --source hist1.GNCEL hist1.GNCELB

Paths ending in 'late' and 'both' share exactly the same coefficients and scores.
Retain v2 with the original code and prior as the high-complexity reference.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor

from _rars_counter2 import render, write
from _rars_lab import View
from _rars_probe import inputs
from _rars_spread import old
from _rars_transfer import evidence


# ---- Paired interventions
def receive(vs: list[View], fields: dict, y: Tensor) -> dict:
    """Give every source a common receiver. Compare v2 against a single early message."""
    out = Counter()
    for i, v in enumerate(vs):
        target = v.mapping[y]
        book = render(v, target, "center")
        for name, z in fields.items():
            p = z[i].softmax(1) if isinstance(z, list) else v.project(z.softmax(1))
            out[name] += v.forward(.75 * write(book, p, target))[:, v.mapping]
    return out


def mix(out: dict, name: str, outputs: dict, shallow: Tensor, coefficients: list[float], probability: bool = False) -> None:
    """Use identical augmentation on both sides of each fixed interpolation."""
    for key, z in outputs.items():
        out[name + "/no/" + key] = z
        for beta in coefficients:
            out[f"{name}/log{int(beta*100)}/{key}"] = z.lerp(shallow, beta)
            if probability:
                p = z.softmax(1).lerp(shallow.softmax(1), beta)
                out[f"{name}/prob{int(beta*100)}/{key}"] = p.clamp_min(1.e-12).log()


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare the same interventions against v2 and the one-source controls."""
    bank = inputs(args, idx, data)
    k = vs[0].k
    y = data["labels"][data["ids"]]
    out = old(vs, data, bank, raw)
    fields = {"S": [s["s"] for s in bank["sparse"]], "J": bank["joint"]}
    for source in args.source:
        z, _ = evidence(source, args, idx, data, bank, 0, vs[0])
        fields[source.split(".")[-1]] = z
    receivers = receive(vs, fields, y)
    correction = out["oldprior"] - raw
    direct = dict(late=out["oldprior"], legacy=out["oldwrite"])
    direct.update({key: value + correction for key, value in receivers.items()})
    alpha = .25 * len(vs)
    for key, adjusted in direct.items():
        out["original/" + key] = (.75 - alpha) * adjusted + .25 * out["sparse"] + alpha * out["joint"]
    if not torch.allclose(out["original/late"], out["v2late"], atol=1.e-5):
        raise ValueError("Late anchor changed")
    if not torch.allclose(out["original/legacy"], out["v2"], atol=1.e-5):
        raise ValueError("v2 anchor changed")
    for src in args.source:
        key = src.split(".")[-1]
        z = fields[key][k:]
        out[key + "/alone"] = z
        chosen = {"late": raw, "both": receivers[key], "J": receivers["J"], "S": receivers["S"]}
        mix(out, key, chosen, z, [.25, .4, .5, .6, .75], True)
        # A strong output-only control with the v2 J at the original coefficient.
        for label, val in chosen.items():
            out[f"{key}/plusJ/{label}"] = (.75 - alpha)*val + .25*z + alpha*out["joint"]
    mix(out, "J", dict(late=raw, **receivers), out["joint"], [.25, .5, .75])
    return out
