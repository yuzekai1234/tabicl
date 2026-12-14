"""Transmit unpooled score contributions via separate frozen head coordinates.

    bash scripts/run_rars_lab.sh book1 8 heads --source GNCELB --args cut1.CEA --panel half1 --evidence hbank1

Visible supports receive evidence from the same two folds as the direct read.
All unpooled group contributions sum to the G logit minus its fitted intercept.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_accum import _boxes
from _rars_balance import signal
from _rars_energy import terms
from _rars_gain import compare
from _rars_lab import View
from _rars_map import center, support
from _rars_probe import inputs
from _rars_quota import prior
from tabicl._model._anchor_fold import FoldReadout


# ---- Decompose the shallow likelihood without another fitted classifier
def contribution(data: dict, pattern: str) -> tuple:
    """Use the exact likelihood decomposition and leave the class offset separate."""
    u, y, dst, c, _, _, order, labels, ids = support(data)
    stats = terms(u, y, dst, c, data["meta"]["seed"], set(pattern))
    stats.update(_boxes(u, y, dst, c))
    matrices = [stats[s] for s in pattern]
    widths = [z.size(2) for z in matrices]
    theta = torch.cat(matrices, 2)
    k, l = len(ids), len(pattern)
    output = theta.new_zeros(len(dst), c)
    split = theta.new_zeros(len(dst), c, l)
    a, b = order.tensor_split(2)
    for fit, test in ((a, b), (b, a), (torch.arange(k, device=u.device), slice(k, None))):
        scale = theta[fit].var(0).mean(0).sqrt().clamp_min(.1)
        model = FoldReadout.fit(theta[fit]/scale, labels[ids[fit]], torch.bincount(y, minlength=c), k)
        design = theta[test]/scale
        output[test] = model.apply(design)
        parts = ((design-model.mean) * model.weight).split(widths, dim=-1)
        over = torch.stack([v.sum(2) for v in parts], dim=2)
        if not torch.allclose(output[test], center(over.sum(2)+model.offset), rtol=.0001, atol=.001):
            raise ValueError("Inconsistent contribution")
        split[test] = center(over)
    return output, split, order


def project(v: View, parts: Tensor, p: Tensor) -> Tensor:
    """For digits, pull original logits through the local log-sum-exp derivative."""
    total = v.project(p)
    result = parts.new_zeros(len(parts), v.c, parts.size(2))
    result.index_add_(1, v.mapping, parts * (p/total[:, v.mapping].clamp_min(1.e-9))[..., None])
    return center(result)


def frames(v: View, target: Tensor, n: int) -> tuple:
    """Distribute the sum across head groups and compare with circularly permuted coordinates."""
    block = v.pred.tf_icl.blocks[0]
    attn = block.attn
    h = v.h[0, :v.k].float().mean(0)
    label = v.pred.y_encoder(torch.arange(v.c, device=h.device)[None].float())[0].float()
    value = F.linear(block.norm1(h+label), attn.in_proj_weight.chunk(3)[2].float())
    value = value - value.mean(0)
    heads = int(attn.num_heads)
    if n > heads:
        raise ValueError("More groups than heads")
    mask = torch.arange(heads, device=h.device) % n
    ramp = F.one_hot(mask, n).T.repeat_interleave(value.shape[1]//heads, 1)
    out = F.linear(ramp[:, None]*value, attn.out_proj.weight.float())
    base = out.sum(0)
    return base, out, torch.stack([base.roll(j*value.size(1)//n, 1) for j in range(n)])


def messages(v: View, y: Tensor, z: Tensor, t: Tensor, parts: Tensor, order: Tensor) -> dict:
    """Write common, orthogonal, and head-specific measures of uncertainty."""
    k = v.k
    target = v.mapping[y]
    freq = F.one_hot(target, v.c).float().mean(0)
    p, q = [v.project(w.softmax(1)) for w in (z, t)]
    values = project(v, parts, z.softmax(1))
    base, frame, rotation = frames(v, target, parts.size(-1))
    ref = (.5*(p+q)-freq) @ base
    def log(a: Tensor) -> Tensor:
        return a.clamp_min(.0001).log()
    def scale(msg: Tensor) -> Tensor:
        res = msg.clone()
        for held in order.tensor_split(2):
            res[held] *= (ref[held].norm()/msg[held].norm().clamp_min(.001)).clamp_max(20.)
        res[k:] *= (ref[:k].norm()/msg[:k].norm().clamp_min(.001)).clamp_max(20.)
        return res
    common = scale(((log(p)+log(q))*.5-log(freq)) @ base)
    diff = scale((log(q)-log(p)) @ base.roll(119, 1))
    out = dict(main=common, cross=common+.5*diff)
    for tag, evidence in (("all", values), ("dif", values-values.mean(-1, keepdim=True)),
                          ("simple", 2.*values.tanh())):
        for key, frame_ in (("head", frame), ("shift", rotation)):
            msg = scale(torch.einsum("ncg,gcd->nd", evidence, frame_))
            prefix = tag+"_"+key
            out[prefix] = msg
            out[prefix+"_half"] = common+.5*msg
            out[prefix+"_both"] = common+msg
            out[prefix+"_small"] = .5*msg
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Keep calibrated logits as a strong common control, vary their internal factorization."""
    bank = inputs(args, idx, data)
    z, parts, order = contribution(data, args.source[0])
    t = signal(args.args[0], args, idx, data, bank, vs[0])
    y, ids = data["labels"], data["ids"]
    adjust = prior(y, ids, z.shape[1])
    score, corr = Counter(), 0.
    for v in vs:
        corr = corr + prior(v.y, ids, v.c)[v.mapping]
        for name, value in messages(v, y[ids], z-adjust, t-adjust, parts, order).items():
            score[name] += v.forward(.5*value[None])[:, v.mapping]
    return compare(data, z, t, corr, raw, score)
