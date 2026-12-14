"""Separate held-out score quality from direct accuracy by changing only the support cross-fit.

    bash scripts/run_rars_lab.sh honest1 4 honest --panel half1 --evidence hbank1 \
        --source GNCELBR --args tree1.last+E

All readouts are identical on Q. Full resubstitution on A is a negative
control, marked in_sample, and must never be selected as a proper candidate.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_channels import project
from _rars_counter2 import render
from _rars_cycle import estimate
from _rars_joint_fit import group
from _rars_lab import View
from _rars_law import evidence
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import rotate


# ---- Receiver construction
def partitions(order: Tensor, y: Tensor, count: int, stratify: bool) -> list[Tensor]:
    """Place consecutive members of a class in distinct folds when stratified."""
    if stratify:
        order = order[torch.argsort(y[order], stable=True)]
        return [order[j::count] for j in range(count)]
    return list(order.tensor_split(count))


def fold_outputs(
    observations: list[Tensor], target: Tensor, counts: Tensor, order: Tensor, n: int, even: bool, penalty: float,
) -> tuple:
    """Keep Q outside this loop. The label histograms and scales exclude the receiving fold."""
    k, c = len(target), len(counts)
    folds = partitions(order, target, n, even)
    z = observations[0].new_zeros(k, c)
    parts = z.new_zeros(k, c, len(observations))
    for j, held in enumerate(folds):
        source = torch.cat([s for i, s in enumerate(folds) if i != j])
        pop = counts+torch.bincount(target[source], minlength=c)*(k/len(source))
        score, axes = estimate([a[source] for a in observations], target[source], pop,
                               [a[held] for a in observations], penalty)
        z[held] = score
        parts[held] = axes
    return z, parts, folds


def encode(
    v: View, labels: Tensor, p: Tensor, parts: Tensor, folds: list[Tensor], target: str,
) -> Tensor:
    """Use no label learned outside a message's calibration fold for receiver scaling."""
    y = v.mapping[labels]
    pi = F.one_hot(y, v.c).float().mean(0)
    base = render(v, y, "center")
    base = base-base.mean(0)
    g = v.project(p)
    ref = (g-pi) @ base
    value = (g.clamp_min(.0001).log()-pi.clamp_min(.0001).log()) @ base
    detail = project(v, parts, p)
    res = rotate(detail-detail.mean(2, keepdim=True), base, "walsh", 0)

    def normalize(x: Tensor) -> Tensor:
        out = torch.empty_like(x)
        k = v.k
        for rows in folds:
            out[rows] = x[rows]*(ref[rows].norm()/x[rows].norm().clamp_min(.001)).clamp_max(100.)
        out[k:] = x[k:]*(ref[:k].norm()/x[:k].norm().clamp_min(.001)).clamp_max(100.)
        return out

    common = normalize(value)
    extra = normalize(res)
    if target == "double":
        return .5*common+.25*extra
    if target == "tied":
        return .25*(common+extra)
    raise ValueError(target)


# ---- Matched direct read for all variants
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare support label availability without changing the score model for Q."""
    bank = inputs(args, idx, data)
    blocks, counts, order, y, ids = group(data, args.source[0])
    tree = evidence(args.args[0], args, idx, data, bank, vs[0])
    k, c = len(ids), len(counts)
    obs = blocks+[tree]
    truth = y[ids]
    prior_shift = prior(y, ids, c)
    full_z, full_terms = estimate([a[:k] for a in obs], truth, torch.bincount(y, minlength=c), obs)
    q = full_z[k:]
    pred, adj = Counter(), 0.
    for v in vs:
        adj = adj+prior(v.y, ids, v.c)[v.mapping]
    hypotheses = [
        ("current", 2, False, 4.), ("even", 2, True, 4.), ("more", 4, False, 4.),
        ("even4", 4, True, 4.), ("more8", 8, False, 4.), ("even8", 8, True, 4.),
        ("light", 2, False, 2.), ("heavy", 2, False, 8.), ("even8light", 8, True, 2.),
        ("in_sample", 0, False, 4.),
    ]
    for name, n, stratify, penalty in hypotheses:
        if n:
            fit, parts, folds = fold_outputs(obs, truth, counts, order, n, stratify, penalty)
        else:
            fit, parts, folds = full_z[:k], full_terms[:k], [order]
        p = (torch.cat((fit, q))-prior_shift).softmax(1)
        components = torch.cat((parts, full_terms[k:]))
        for v in vs:
            for strength in ("tied", "double"):
                delta = encode(v, truth, p, components, folds, strength)
                pred[name+"/"+strength] += v.forward(delta[None])[:, v.mapping]
    out = {}
    for name, logits in {"off": raw, **pred}.items():
        for w in (0, 50, 60):
            out[f"{w}/"+name] = (logits+adj).lerp(q, .01*w)
    return out
