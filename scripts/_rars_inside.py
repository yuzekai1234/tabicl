"""Paired score then feature transport: can the native row stack read unpooled evidence?

    bash scripts/run_rars_lab.sh inside1 4 inside --panel bins1 --evidence bbank1 --source GNCELBR --args bbank1.CEA

Additional groups consume feature-side FLOPs, not extra examples. Include a
size-matched all-zero group and repeated-evidence controls. Original groups
are untouched. Every field is cross-fitted on the same support.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor

from _rars_balance import signal
from _rars_channels import project
from _rars_curve import branches
from _rars_design import encode
from _rars_gain import compare
from _rars_lab import View
from _rars_map import center
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import read


# ---- Standardize by receiver folds and group by digit
def normalize(value: Tensor, order: Tensor) -> Tensor:
    """Do not change group membership based on the query batch."""
    k = len(order)
    a, b = order.tensor_split(2)
    out = torch.empty_like(value)
    for rows, dst in ((a, a), (b, b), (order, slice(k, None))):
        fit = value[rows]
        out[dst] = ((value[dst]-fit.mean(0))/fit.std(0).clamp_min(.01)).clamp(-5., 5.)
    return out


def options(v: View, p: Tensor, q: Tensor, terms: Tensor, widths: list[int], order: Tensor) -> dict:
    """Produce at most C-1 groups with three continuous coordinates each."""
    a, b = v.project(p), v.project(q)
    def log(t: Tensor) -> Tensor:
        return t.clamp_min(1.e-4).log()
    z, t = center(log(a)), center(log(b))
    avg = .5*(z+t)
    mean = .5*(a+b)
    projected = project(v, terms, p)
    chunks = torch.stack([t.sum(2) for t in projected.split(widths, 2)], 2)
    energy = chunks.norm(dim=2)
    difference = chunks[:,:,0]-chunks[:,:,1]
    empirical = chunks[:,:,3:-1].sum(2)
    pressure = chunks[:,:,-1]
    single = torch.zeros_like(avg)
    out = {}
    for tag, data in (("zero", (single, single, single)), ("ratio", (avg, single, single)),
                      ("post", (mean, single, single)), ("repeat", (avg, avg, avg)),
                      ("pair", (z, t, energy)), ("uncertainty", (avg, z-t, energy)),
                      ("blind", (energy, difference, empirical)),
                      ("shift", (avg, pressure, empirical))):
        out[tag] = normalize(torch.stack(data, 2)[:, :-1], order)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """All variants are matched to the same strong late field."""
    bank = inputs(args, idx, data)
    z, terms, widths, order = read(data, args.source[0])
    t = signal(args.args[0], args, idx, data, bank, vs[0])
    labels, ids = data["labels"], data["ids"]
    shift = prior(labels, ids, z.size(1))
    p, q = [(s-shift).softmax(1) for s in (z, t)]
    x = torch.cat((data["x"][ids], data["query"]))
    scores, corr = Counter(), 0.
    for v in vs:
        y = v.y[ids]
        corr = corr + prior(v.y, ids, v.c)[v.mapping]
        write = branches(v, labels[ids], p, q, terms, widths, order)
        for tag in ("main", "both"):
            scores[tag] += v.forward(write[tag][None])[:, v.mapping]
        for key, groups in options(v, p, q, terms, widths, order).items():
            h = encode(model, x, y, groups[None].contiguous())
            change = h-v.h.float()
            scores[key] += v.forward(change)[:, v.mapping]
            scores[key+"_both"] += v.forward(change+write["both"][None])[:, v.mapping]
            scores[key+"_half"] += v.forward(.5*change)[:, v.mapping]
    out = compare(data, z, t, corr, raw, scores)
    return {key: val for key, val in out.items() if key.split("/")[0] in ("only", "mid", "fit")}
