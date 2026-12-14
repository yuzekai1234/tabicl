"""Test complementary label residuals on the real rows of A.

    bash scripts/run_rars_lab.sh soft1 12 soft --source hist1.GNCELB --args J

Only y_A is used in these equations. Query labels never enter the receiver.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_consensus import single
from _rars_counter2 import render
from _rars_lab import View
from _rars_probe import inputs
from _rars_transfer import evidence


# ---- Self-label subtraction
def latent(v: View, target: Tensor, p: Tensor, q: Tensor) -> tuple:
    """Consensus and disagreement dictionaries in native value space."""
    pi = F.one_hot(target, v.c).float().mean(0)
    book = render(v, target, "center")
    first = (.5*(p+q) - pi) @ book
    second = (p-q) @ book.roll(137, 1)
    return first, second, book


def interventions(v: View, y: Tensor, z: Tensor, t: Tensor) -> dict:
    """Separate the visible label injection from the update in value-space coordinates."""
    label = v.mapping[y]
    hot = F.one_hot(label, v.c).float()
    p, q = v.project(z.softmax(1)), v.project(t.softmax(1))
    center = .5*(p + q)
    value, change, book = latent(v, label, p, q)
    basis = render(v, label, "plain")
    delta = (value + change) * .5
    out = {"dc": v.forward(delta[None]), "mean": v.forward(.5*value[None])}
    mean_residual = center[:v.k]-hot
    prior = hot.mean(0)
    for label, coeff in (("res", mean_residual), ("freq", prior - hot), ("common", center[:v.k]-prior)):
        soft = coeff @ basis
        native = coeff @ book
        for name, shift in (("y", soft), ("v", native)):
            for strength in (-.25, .25, .5):
                edit = delta.clone()
                edit[:v.k] += strength * shift
                out[f"{label}_{name}{strength}"] = v.forward(edit[None])
    for strength in (.1, .25, .5, .75):
        plain = torch.zeros_like(delta)
        plain[:v.k] += strength * (mean_residual @ basis)
        out[f"soft{strength}"] = v.forward(plain[None])
        out[f"both{strength}"] = v.forward((plain + .5*value)[None])
    return out


def channels(deep: dict, raw: Tensor, evidence: Tensor) -> dict:
    """Use the same pair of calibrated logits for all label interventions."""
    out = {}
    for name, z in {"off": raw, **deep}.items():
        out["write/" + name] = z
        out["half/" + name] = z.lerp(evidence, .5)
        out["two/" + name] = z.lerp(evidence, 2./3.)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Test all arms under the shared shift strength and observations."""
    bank = inputs(args, idx, data)
    z, y = evidence(args.source[0], args, idx, data, bank, 0, vs[0])
    peer = single(bank, args.args[0], len(y))
    out = Counter()
    for v in vs:
        for name, pred in interventions(v, y, z, peer).items():
            out[name] += pred[:, v.mapping]
    return channels(out, raw, .5*(z + peer)[len(y):])
