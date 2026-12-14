"""Lift the additive terms of one cross-fitted likelihood to a common sparse/dense frame.

    bash scripts/run_rars_lab.sh pool1 8 unpool --panel half1 --evidence hbank1 --source GNCELBR --args cut1.CEA

A scalar output sum has a large nullspace. We measure whether the frozen context
can still use the omitted contrasts inside it. Never fit a projection on queries.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_accum import _boxes
from _rars_balance import signal
from _rars_channels import project
from _rars_counter2 import render
from _rars_energy import terms
from _rars_gain import compare
from _rars_lab import View
from _rars_map import support
from _rars_probe import inputs
from _rars_quota import prior
from _rars_tangent_kernel import _kernel
from tabicl._model._anchor_fold import FoldReadout


# ---- Factorization of a single fitted log score
def read(data: dict, pattern: str) -> tuple:
    """Return the scalar predictor, signed contributions, their widths and fold partitions."""
    u, y, q, c, _, _, order, labels, ids = support(data)
    stats = terms(u, y, q, c, data["meta"]["seed"], set(pattern))
    stats.update(_boxes(u, y, q, c))
    if "R" in pattern or "P" in pattern:
        stats.update(_kernel(u, y, q, c, "hybrid"))
    mats = [stats[s] for s in pattern]
    widths = [z.size(2) for z in mats]
    t = torch.cat(mats, 2)
    del stats, mats
    counts = torch.bincount(y, minlength=c)
    k = len(ids)
    out = t.new_zeros(len(q), c)
    a, b = order.tensor_split(2)
    tr = torch.arange(k, device=q.device)
    final = torch.empty_like(t)
    for fit, dest in ((a, b), (b, a), (tr, slice(k, None))):
        scale = t[fit].var(0).mean(0).sqrt().clamp_min(.1)
        head = FoldReadout.fit(t[fit]/scale, labels[ids[fit]], counts, k)
        design = t[dest]/scale
        out[dest] = head.apply(design)
        final[dest] = (design-head.mean) * head.weight
    return out, final, widths, order


def rescale(value: Tensor, ref: Tensor, order: Tensor) -> Tensor:
    """Support folds use their own RMS, query scaling uses OOF support RMS."""
    k = len(order)
    out = torch.empty_like(value)
    for block in order.tensor_split(2):
        out[block] = value[block]*(ref[block].norm()/value[block].norm().clamp_min(.001)).clamp_max(100.)
    out[k:] = value[k:]*(ref[:k].norm()/value[:k].norm().clamp_min(.001)).clamp_max(100.)
    return out


def rotate(z: Tensor, base: Tensor, mode: str, seed: int) -> Tensor:
    """Change the basis but preserve all signed contributions separately."""
    g, d = z.shape[-1], base.shape[1]
    if mode == "isotropic":
        keys = torch.randn(g, base.shape[0], d, generator=torch.Generator(device=base.device).manual_seed(seed),
                           device=base.device) / d**.5
    elif mode == "reverse":
        keys = torch.stack([base.roll(-j*d//g, 1) for j in range(g)])
    elif mode == "walsh":
        index = torch.arange(d, device=base.device)
        masks = []
        for j in range(g):
            code = index & j
            sign = torch.ones_like(index)
            for _ in range(g.bit_length()):
                sign = sign*(1.-2.*(code % 2))
                code = code//2
            masks.append(sign)
        keys = torch.stack(masks)[:, None, :] * base
    else:
        keys = torch.stack([base.roll(j*d//g, 1) for j in range(g)])
    return torch.einsum("ncg,gcd->nd", z, keys)


# ---- Pairwise comparisons under identical output fits
def messages(
    v: View, p: Tensor, q: Tensor, labels: Tensor, factors: Tensor, widths: list[int], order: Tensor
) -> dict:
    """Lift likelihood factors and measure signal outside the pooled prediction."""
    y = v.mapping[labels]
    pi = F.one_hot(y, v.c).float().mean(0)
    z = project(v, factors, p)
    chunk = torch.stack([u.sum(2) for u in z.split(widths, 2)], 2)
    p, q = v.project(p), v.project(q)
    base = render(v, y, "center")
    base = base - base.mean(0)
    ref = ((p+q)*.5-pi) @ base
    def log(t: Tensor) -> Tensor:
        return t.clamp_min(.0001).log()
    common = rescale(((log(p)+log(q))*.5-log(pi)) @ base, ref, order)
    ans = {"main": .5*common, "one": .5*rescale((log(p)-log(pi)) @ base, ref, order)}
    for label, values in (("group", chunk), ("fine", z)):
        null = values - values.mean(2, keepdim=True)
        for mode in ("roll", "walsh", "isotropic", "reverse"):
            for key, item in (("all", values), ("null", null)):
                delta = rescale(rotate(item, base, mode, 123), ref, order)
                tag = f"{label}_{mode}_{key}"
                ans[tag] = .25*delta
                ans[tag+"_both"] = .5*common + .25*delta
    return ans


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """No extra class readout has access to a support or query result after the branch point."""
    bank = inputs(args, idx, data)
    z, factors, widths, order = read(data, args.source[0])
    t = signal(args.args[0], args, idx, data, bank, vs[0])
    ids, labels = data["ids"], data["labels"]
    shift = prior(labels, ids, z.size(1))
    p, q = [(src-shift).softmax(1) for src in (z, t)]
    scores, adj = Counter(), 0.
    for v in vs:
        adj = adj + prior(v.y, ids, v.c)[v.mapping]
        for tag, effect in messages(v, p, q, labels[ids], factors, widths, order).items():
            scores[tag] += v.forward(effect[None])[:, v.mapping]
    out = compare(data, z, t, adj, raw, scores)
    return {key: a for key, a in out.items() if key.split("/")[0] in ("only", "mid", "fit", "avg")}
