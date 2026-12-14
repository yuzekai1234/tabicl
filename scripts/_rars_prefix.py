"""Factor residual evidence across the original column groups before the row transformer.

    bash scripts/run_rars_lab.sh group1 8 prefix --source GNCELB --args cut1.CEA --panel half1 --evidence hbank1

Only the active features are embedded. U contributes histogram counts and no tokens.
The first test measures whether the group-specific field merits a late-only control.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_counter2 import render
from _rars_gain import compare
from _rars_lab import View
from _rars_map import support
from _rars_probe import inputs
from _rars_quota import prior
from tabicl._model._tiled_context import _columns


# ---- Omitted mass in the frozen groups
def _distribution(src: Tensor, dst: Tensor, y: Tensor, c: int) -> Tensor:
    """Sum multiscale class contrasts conditional on the unaltered native group."""
    n, width, size = src.shape
    ref = src.permute(1, 2, 0).reshape(-1, n).contiguous()
    order = ref.sort(1).values
    a = torch.searchsorted(order, ref).view(width, size, n)
    b = torch.searchsorted(order, dst.permute(1, 2, 0).reshape(-1, len(dst)).contiguous())
    b = b.view(width, size, len(dst))
    pi = (torch.bincount(y, minlength=c)+.5)/(n+.5*c)
    output = dst.new_zeros((width, len(dst), c))
    for bins in (2, 4, 8, 16):
        if bins**size > 65536:
            break
        def code(values: Tensor) -> Tensor:
            v = (values*bins//n).clamp_max(bins-1)
            key = v[:, 0]
            for j in range(1, size):
                key = key * bins + v[:, j]
            return key
        key, dest = code(a), code(b)
        freq = dst.new_zeros((width, (bins**size)*c))
        freq.scatter_add_(1, key*c+y, torch.ones_like(key, dtype=dst.dtype))
        votes = freq.view(width, -1, c).gather(1, dest[..., None].expand(-1, -1, c))
        output += (votes + 8.*pi)/(votes.sum(-1, keepdim=True)+8.) - pi
    return output / 4.


def field(col, x: Tensor, q: Tensor, y: Tensor, c: int) -> Tensor:
    """Process in fixed-size pieces, without mixing one query with another."""
    a = col.feature_grouping(x[None])[0]
    b = col.feature_grouping(q[None])[0]
    width = max(1, min(128, 2**21//(max(len(x), len(q))*c)))
    return torch.cat([_distribution(l, r, y, c) for l, r in zip(a.split(width, 1), b.split(width, 1))])


def encode(model, x: Tensor, labels: Tensor, mass: Tensor, method: str, amount: float) -> Tensor:
    """Use the official first-block precision, real groups, and unmoved CLS tokens."""
    col, row = model.col_embedder, model.row_interactor
    groups = col.feature_grouping(x[None])
    k, c = len(labels), mass.size(-1)
    target = col.y_encoder(labels.float()[None]).unsqueeze(1)
    basis = col.y_encoder(torch.arange(c, device=x.device)[None].float())[0]
    hot = F.one_hot(labels.long(), c).float()
    avg = (hot/hot.sum(0).clamp_min(1.)).T
    cls = row.num_cls
    _, length, width, _ = groups.shape
    output = x.new_empty(1, length, cls+width, col.embed_dim)
    tile = max(1, 2**18//length)
    for start in range(0, width, tile):
        end = min(start+tile, width)
        src = groups[:, :, start:end].transpose(1, 2)
        residual = mass[start:end]
        if method == "input":
            u = col.in_linear(src)
            u[:, :, :k] += target
            u += amount*(residual @ basis)
            for j, block in enumerate(col.tf_col.blocks):
                with torch.autocast("cuda", enabled=j != 0):
                    u = block.induced_attention(u, k)
        else:
            u = _columns(col, src, target, "first").float()
            carrier = avg @ u[0, :, :k]
            if method == "random":
                carrier = carrier.roll(61, dims=-1)
            if method == "axis":
                carrier = basis
            u = u + amount * (residual @ carrier)
        output[:, :, cls+start:cls+end] = u.transpose(1, 2)
    output[:, :, :cls] = row.cls_tokens
    with torch.autocast("cuda"):
        h = [row._aggregate_embeddings(rows) for rows in output.split(max(1, 2**18//(width+cls)), 1)]
    return torch.cat(h, dim=1).float()


# ---- Screen the group-specific field against the same common late fit
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """A joint intervention at the column stage, the ICL input or both."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    u, missing, q, c, _, _, _, labels, ids = support(data)
    mass = field(model.col_embedder, u, q, missing, c)
    shift = prior(labels, ids, c)
    common = .5*((z-shift).softmax(1) + (t-shift).softmax(1))
    result, corr = Counter(), 0.
    for v in vs:
        corr = corr + prior(v.y, ids, v.c)[v.mapping]
        target = v.y[ids].long()
        pi = F.one_hot(target, v.c).float().mean(0)
        base = render(v, target, "center")
        delta = .5*((v.project(common)-pi) @ base)[None]
        result["value"] += v.forward(delta)[:, v.mapping]
        p = v.project(mass.flatten(0, 1)).view(*mass.shape[:2], v.c)
        for method, amount in (("input", .1), ("input", -.1), ("input", .5), ("output", .5),
                               ("output", 1.), ("output", 2.), ("random", 1.), ("axis", .5)):
            tag = method + str(amount)
            h = encode(model, q, target, p, method, amount)
            edit = h - v.h.float()
            result[tag] += v.forward(edit)[:, v.mapping]
            result[tag + "_value"] += v.forward(edit + delta)[:, v.mapping]
    return compare(data, z, t, corr, raw, result)
