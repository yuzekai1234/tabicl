"""Use native heads for marginal corrections, preserving the omitted-class association.

    bash scripts/run_rars_lab.sh dep1 8 copula --source GNCELB --args J T --panel half1 --evidence hbank1

Only tasks that need two heads have an association to preserve. Neither geometry
nor decisions use evaluation labels; the same direct fusion is used on both arms.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_binding import adapted
from _rars_consensus import single
from _rars_lab import View
from _rars_probe import inputs
from _rars_quota import prior
from _rars_split import dictionaries


# ---- Conditional odds on the legal support
def factor(vs: list[View], z: Tensor) -> Tensor:
    """Map a joint logit vector to the product of its marginals at all legal codes."""
    p = z.softmax(1)
    return sum(v.project(p).clamp_min(1.e-20).log()[:, v.mapping] for v in vs)


def receiver(v: View, y: Tensor, z: Tensor, peer: Tensor, shift: Tensor) -> dict:
    """Rescale both beliefs to the anchor prior and use a native disagreement dictionary."""
    label = v.mapping[y]
    book, extra = dictionaries(v, label)
    other = extra["V"]
    other = other * (book.norm()/other.norm().clamp_min(.0001))
    freq = F.one_hot(label, v.c).float().mean(0)
    p, q = [v.project((field - shift).softmax(1)) for field in (z, peer)]
    signal = (.5*(p+q) - freq) @ book
    contrast = (q-p) @ other
    return dict(off=v.forward(), mean=v.forward(.5*signal[None]),
                response=v.forward(.5*(signal + contrast)[None]))


def ablate(vs: list[View], data: dict, z: Tensor, peer: Tensor) -> dict:
    """One uniform formula for every dataset: log base plus marginal corrections."""
    labels, ids = data["labels"], data["ids"]
    y = labels[ids]
    shift = prior(labels, ids, z.shape[1])
    pred = Counter()
    correction = 0.
    for v in vs:
        correction = correction + prior(v.y, ids, v.c)[v.mapping]
        for key, value in receiver(v, y, z, peer, shift).items():
            pred[key] += value[:, v.mapping]
    out = {}
    k = len(ids)
    joint = .5*(z[k:] + peer[k:])
    prior_only = (torch.bincount(labels, minlength=joint.size(1)) + 1.).log()[None]
    product = factor(vs, joint)
    residue = joint.log_softmax(1) - product
    unconditional = prior_only.log_softmax(1) - factor(vs, prior_only)
    for label, deep in pred.items():
        d = deep + correction
        out[f"only/{label}"] = d
        for beta in (.25, .5, 2./3., .75):
            off = joint.lerp(d, beta)
            out[f"plain{beta:.2f}/{label}"] = off
            out[f"prior{beta:.2f}/{label}"] = off + beta * unconditional
            out[f"assoc{beta:.2f}/{label}"] = off + beta * residue
            out[f"mixed{beta:.2f}/{label}"] = off + beta * .5*(residue + unconditional)
        # Iterative proportional fitting: preserve the shallow higher-order association.
        tab = joint
        for i in range(4):
            for v in vs:
                prob = v.project(joint.softmax(1)).clamp_min(1.e-12).log()
                # A joint sum cannot directly recover unconstrained per-head predictions.
                # Use marginals of the current legal-code deep distribution as targets.
                goal = v.project(d.softmax(1)).clamp_min(1.e-12).log()
                log = v.project(tab.softmax(1)).clamp_min(1.e-12).log()
                tab = tab + (.5*(goal+prob) - log)[:, v.mapping]
        out[f"ipf/{label}"] = tab
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Use the 12 non-native tasks as a labeled subgroup only during reporting."""
    if len(vs) < 2:
        return {}
    bank = inputs(args, idx, data)
    z = signal(args.source[0], args, idx, data, bank, vs[0])
    out = {}
    for label in args.args:
        t = single(bank, label, vs[0].k)
        joint = .5*(z+t)
        out[label + "/alone"] = joint[vs[0].k:]
        for grid in ("fixed", "wide", "balanced", "square"):
            selected = adapted(model, vs, data, joint, grid)
            for key, pred in ablate(selected, data, z, t).items():
                out[label + "/" + grid + "/" + key] = pred
    return out
