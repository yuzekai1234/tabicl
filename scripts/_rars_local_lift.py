"""Transport conditional scores through the exact label counterfactual of each receiving row.

    bash scripts/run_rars_lab.sh loclift1 4 local_lift --panel bins1 --evidence bbank1 \
        --source GNCELBR --args CE

For centered class weights, the beta and projection biases cancel. The
nonseparable part is due entirely to the LayerNorm denominator. Compute the
whole family with one row projection, independent of the number of groups.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_joint_fit import group, observation, solve
from _rars_lab import View
from _rars_law import separate
from _rars_map import center
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import rescale, rotate


# ---- Conditional effect, intercept and interaction
def render_local(v: View, ratio: Tensor, terms: Tensor) -> tuple:
    """Compute exact signed contrasts of projected first-block values, before any attention."""
    block = v.pred.tf_icl.blocks[0]
    h = v.h[0].float()
    labels = torch.arange(v.c, device=h.device)[None].float()
    emb = v.pred.y_encoder(labels)[0].float()
    def linear(value: Tensor) -> Tensor:
        w = block.attn.in_proj_weight.chunk(3)[2].float()
        return F.linear(F.linear(value*block.norm1.weight.float(), w), block.attn.out_proj.weight.float())

    h, emb = center(h), center(emb)
    u, e = linear(h), linear(emb)
    sigma = (h.square().sum(1, keepdim=True)+emb.square().sum(1)+2.*h @ emb.T)/h.size(1)
    inv = (sigma.clamp_min(0.)+block.norm1.eps).rsqrt()
    alpha = ratio*inv
    ordinary = alpha @ e
    interactive = u*alpha.sum(1, keepdim=True)
    # The Walsh lift is linear before taking the per-row normalization.
    terms = center(terms)*inv[..., None]
    signals = rotate(terms, e, "walsh", 0)
    unit = e.new_ones((1, e.size(1)))
    signals = signals+u*rotate(terms.sum(1, keepdim=True), unit, "walsh", 0)
    sample = torch.arange(min(7, len(u)), device=h.device)
    direct = block.norm1(h[sample, None]+emb[None])
    direct = F.linear(F.linear(direct, block.attn.in_proj_weight.chunk(3)[2].float()),
                      block.attn.out_proj.weight.float())
    check = (direct*ratio[sample, :, None]).sum(1)
    if (check-(ordinary+interactive)[sample]).norm() > .0005*(check.norm()+.01):
        raise ValueError("Failed factorization of counterfactual transport")
    return ordinary, interactive, signals


def messages(v: View, y: Tensor, p: Tensor, parts: Tensor, order: Tensor) -> dict:
    """Counterfactual label intervention, its linear component, and the interaction component."""
    mean, res, detail, base, ref = separate(v, y, p, parts, order)
    pi = F.one_hot(v.mapping[y], v.c).float().mean(0)
    prob = v.project(p)
    ratio = center(prob.clamp_min(.0001).log()-pi.clamp_min(.0001).log())
    linear, interaction, raw_res = render_local(v, ratio, detail)
    def norm(t: Tensor) -> Tensor:
        return rescale(t, ref, order)

    exact = norm(linear+interaction)
    first = norm(linear)
    residual = norm(raw_res)
    difference = norm(exact-mean)
    h = v.h[0].float()
    # Compare the acquisition of a common coordinate against a binary sign inversion.
    interaction = norm(interaction)
    variance = (h.var(1)/h[:v.k].var(1).mean()).sqrt()[:, None].clamp(.1, 5.)
    return {
        "fixed": mean+res, "common": mean, "exact": exact, "linear": first+res,
        "row": exact+res, "full": exact+residual, "factor": mean+residual,
        "interaction": interaction, "together": mean+res+interaction,
        "inverse": mean+res-interaction, "difference": difference,
        "double": mean+res+difference, "subtract": mean+res-difference,
        "scale": (mean+res)*variance, "unscale": (mean+res)/variance,
    }


# ---- Same read and weights
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Do not change the shallow prediction or the ordering across interventions."""
    bank = inputs(args, idx, data)
    obs, counts, order, y, ids = group(data, args.source[0])
    tree = observation(data, bank, vs[0], args.args[0], args, idx)
    z, parts = solve(obs, y[ids], counts, order, tree, .5, 4., 0.)
    p = (z-prior(y, ids, z.size(1))).softmax(1)
    pred, adj = Counter(), 0.
    for v in vs:
        adj = adj+prior(v.y, ids, v.c)[v.mapping]
        for name, delta in messages(v, y[ids], p, parts, order).items():
            pred[name] += v.forward(.25*delta[None])[:, v.mapping]
    out = {}
    for name, logits in {"off": raw, **pred}.items():
        for w in (0, 50, 60):
            out[f"{w}/"+name] = (logits+adj).lerp(z[len(ids):], .01*w)
    return out
