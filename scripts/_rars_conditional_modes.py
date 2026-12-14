"""Keep within-class information erased by marginalization of a local conditional field.

    bash scripts/run_rars_lab.sh modes1 4 conditional_modes --panel bins1 --evidence bbank1 \
        --source GNCELBR --args branch1.last+E

For each omitted class, compress its conditionally relevant observations into
the expectation of signed tests. A paired test and its negation cancel exactly
when pooled. At the same posterior, compare those local conditional signatures
with the marginal likelihood and with direct tests on the receiving row itself.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_families import heads
from _rars_joint_fit import group, solve
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import evidence, separate
from _rars_map import center, distance, support
from _rars_orbit import design
from _rars_probe import inputs
from _rars_unpool import rescale, rotate
from _rars_quota import prior


# ---- Conditional moments of signed features
def conditional(x: Tensor, y: Tensor, q: Tensor, c: int, width: int) -> dict:
    """Compute conditional mean embeddings without allocating the full pairwise matrix."""
    gen = torch.Generator(device=x.device).manual_seed(3251)
    train, target = design(x, q, "mixed")
    ref = torch.randperm(len(x), generator=gen, device=x.device)[:12288]
    src = train[ref]
    labels = y[ref]
    hot = F.one_hot(labels, c).float()
    rotate = torch.randn(src.size(1), width, device=x.device, generator=gen)
    test = torch.tanh(src @ rotate)
    dummy = (torch.rand(test.shape, device=src.device, generator=gen)>.5).float()*2.-1.
    norms = hot.sum(0).clamp_min(1)[:, None]
    mu = (hot.T @ test)/norms
    direct = (target @ rotate).tanh()[:, None, :]
    centers = (hot.T @ src)/norms
    residual = test-mu[labels]
    within = src-centers[labels]
    directions = within @ rotate
    sign = directions.sign()
    sign -= ((hot.T @ sign)/norms)[labels]
    code = torch.cat((test, residual, sign, dummy), 1)
    own = (centers @ rotate).tanh()
    values = torch.cat((hot[:, :, None], hot[:, :, None]*code[:, None, :]), 2).flatten(1)
    blocks = [[], []]
    for piece in target.split(512):
        ds = distance(piece, src)
        closest = ds.amin(1, keepdim=True)
        span = (ds.mean(1, keepdim=True)-closest).clamp_min(1.e-5)
        for intensity, out in zip((8., 32.), blocks):
            k = ((closest-ds)*(intensity/span)).exp()
            cells = (k @ values).reshape(len(piece), c, -1)
            out.append(cells[:, :, 1:]/(cells[:, :, :1]+.5))
    ans = {"direct": direct, "axes": direct-own}
    for name, pieces in zip(("wide", "fine"), blocks):
        for j, item in zip(("raw", "mode", "sign", "dummy"), torch.cat(pieces).chunk(4, 2)):
            ans[name+"_"+j] = item
    return ans


def lift(
    v: View, truth: Tensor, p: Tensor, m: Tensor, order: Tensor, moments: dict,
) -> dict:
    """Transfer both conditional and centered signatures. The posterior is common to the arms."""
    mu, delta, _, book, norm = separate(v, truth, p, m, order)
    prior = F.one_hot(truth, p.size(1)).float().mean(0)
    out = {"entry": mu+delta, "common": mu, "factor": delta}
    for key, obs in moments.items():
        values = obs.expand(len(p), p.size(1), -1)
        cells = values.new_zeros(len(p), v.c, values.size(2))
        weighted = center(cells.index_add_(1, v.mapping, p[:, :, None]*values))
        # For the same class support, separately preserve the location and the evidence shift.
        if len(v.mapping) == v.c:
            centered = center(((p-prior)[:, :, None]*values)[:, v.mapping.argsort()])
        else:
            values = (p-prior)[:, :, None]*values
            centered = center(values.new_zeros(len(p), v.c, values.size(2)).index_add_(1, v.mapping, values))
        for suffix, t in (("post", weighted), ("move", centered)):
            if suffix == "move" and "dummy" in key:
                continue
            message = rotate(F.pad(t, (1, 0)), book, "walsh", 0)
            residual = rescale(message, norm, order)
            out[key+"_"+suffix] = mu+residual
            if suffix == "post" and key in ("wide_mode", "fine_mode", "direct", "wide_dummy", "axes", "wide_raw"):
                out[key+"_extra"] = mu+delta+.5*residual
                out[key+"_alone"] = residual
    return out


# ---- Measurements and paired logits
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Measure whether within-class conditional structure survives the frozen channel."""
    bank = inputs(args, idx, data)
    blocks, count, order, labels, ids = group(data, args.source[0])
    tree = evidence(args.args[0], args, idx, data, bank, vs[0])
    z, m = solve(blocks, labels[ids], count, order, tree, .5, 4., 0.)
    x, u, q, c, *_ = support(data)
    moments = conditional(x, u, q, c, 8)
    p = (z-prior(labels, ids, c)).softmax(1)
    if len(vs)>1:
        vs = encoding(vs, data, model, z, "sparse")
    parts = {"off": heads(vs, ids)}
    for v in vs:
        adjustment = prior(v.y, ids, v.c)
        for name, change in lift(v, labels[ids], p, m, order, moments).items():
            parts.setdefault(name, []).append(v.forward(.25*change[None])+adjustment)
    result = {}
    for name, scores in parts.items():
        for w in (50, 60):
            result[f"{w}/"+name] = soft(vs, scores, z[len(ids):], w*.01)
    return result
