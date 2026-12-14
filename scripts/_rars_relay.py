"""Estimate where the omitted mass lies *inside* each real class using a two-hop redistribution.

    bash scripts/run_rars_lab.sh relay1 8 relay --source GNCELB --args cut1.CEA --panel half1 --evidence hbank1

Receiver i -> omitted U -> same-class active keys. For active receivers the
destination keys are only the other half. No query is a key in either hop.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_gain import compare
from _rars_lab import View
from _rars_map import distance, support
from _rars_probe import inputs
from _rars_quota import prior
from _rars_tangent_kernel import simple


# ---- Sparse return to the real anchor dictionary
def edges(
    x: Tensor,
    dest: Tensor,
    width: int,
    source: Tensor | None = None,
    target: Tensor | None = None,
) -> tuple:
    """Find local edges with an optional restriction to the true training class."""
    width = min(width, len(x))
    indices, weights = [], []
    for i, part in enumerate(dest.split(512)):
        d = distance(part, x)
        if source is not None:
            allowed = target[i*512:i*512+len(part), None] == source
            d.masked_fill_(~allowed, torch.inf)
        v, ix = d.topk(width, largest=False)
        ok = v.isfinite()
        rank = ok.sum(1, keepdim=True).clamp_min(1) - 1
        radius = v.gather(1, rank).clamp_min(.0001)
        z = -4.*v.masked_fill(~ok, 0.)/radius
        w = z.exp() * ok
        indices.append(ix)
        weights.append(w/w.sum(1, keepdim=True).clamp_min(.0001))
    return torch.cat(indices), torch.cat(weights)


def transport(graph: tuple, matrix: Tensor) -> Tensor:
    """Map a feature or value field without explicitly materializing the two-hop product."""
    ix, weight = graph
    width = max(1, 2**22//(ix.size(1)*matrix.size(1)))
    return torch.cat([(matrix[i]*w[..., None]).sum(1) for i, w in zip(ix.split(width), weight.split(width))])


def maps(data: dict, count: int) -> tuple:
    """Construct all paths in original class order. The two native digits use exactly the same graph."""
    _, y, _, c, u, x, order, labels, ids = support(data)
    k = len(ids)
    gen = torch.Generator(device=u.device).manual_seed(data["meta"]["seed"]+189)
    selected = torch.randperm(len(u), generator=gen, device=u.device)[:24576]
    u, y = u[selected], y[selected]
    a, b = order.tensor_split(2)
    path = []
    for fit, dest in ((a, b), (b, a), (torch.arange(k, device=x.device), slice(k, None))):
        landing = edges(x[fit], u, 4, labels[ids[fit]], y)
        first = edges(u, x[dest], count)
        immediate = edges(x[fit], x[dest], count)
        path.append((fit, dest, first, landing, immediate))
    return path, labels[ids], y, c


# ---- Three readouts of the same transition
def transfer(v: View, graph: tuple, delta: Tensor) -> dict:
    """Remove the class mean exactly, leaving only the within-class feature displacement."""
    path, y, hidden, c = graph
    attention = v.pred.tf_icl.blocks[0]
    normalized = attention.norm1(v.active[0].float())
    value = F.linear(F.linear(normalized, attention.attn.in_proj_weight.chunk(3)[2].float()),
                     attention.attn.out_proj.weight.float())
    z = v.h[0, :v.k].float()
    field = torch.cat((z, value), 1)
    total = delta.size(1)
    routed = field.new_zeros(total, field.size(1))
    short, center = torch.zeros_like(routed), torch.zeros_like(routed)
    for fit, dest, first, landing, immediate in path:
        classes = F.one_hot(y[fit], c).float()
        mass = classes.sum(0)
        base = (classes/mass.clamp_min(1.)).T @ field[fit]
        deviations = field[fit]-base[y[fit]]
        routed[dest] = transport(first, transport(landing, deviations))
        short[dest] = transport(immediate, deviations)
        center[dest] = transport(first, base[hidden] - field[fit].mean(0))
    out = {}
    size = delta[0, :v.k].norm()
    for name, message in (("pos", routed), ("local", short), ("res", routed-short),
                          ("class", center), ("complete", routed+center)):
        for axis, part in zip(("h", "v"), message.chunk(2, 1)):
            adj = (size/part[:v.k].norm().clamp_min(.01)).clamp_max(4.) * part[None]
            out[name+"_"+axis] = delta + .5*adj
            if name in ("pos", "res", "complete"):
                out[name+"_"+axis+"_only"] = adj
                out[name+"_"+axis+"_neg"] = delta-.5*adj
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Screen the effect of transporting class-conditional noncentral information."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    graph = maps(data, int(args.args[1]) if len(args.args)>1 else 16)
    ids, labels = data["ids"], data["labels"]
    shift = prior(labels, ids, z.size(1))
    arms, corr = Counter(), 0.
    for v in vs:
        corr = corr + prior(v.y, ids, v.c)[v.mapping]
        delta = simple(v, labels[ids], z, t, shift)
        arms["common"] += v.forward(delta)[:, v.mapping]
        for tag, update in transfer(v, graph, delta).items():
            arms[tag] += v.forward(update)[:, v.mapping]
    return compare(data, z, t, corr, raw, arms)
