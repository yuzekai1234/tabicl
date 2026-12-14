"""Can the frozen context use part of the U evidence orthogonal to both shallow scores?

    bash scripts/run_rars_lab.sh rem1 8 remainder --panel half1 --evidence hbank1 --source GNCELBR --args cut1.CEA

Within one receiving fold the visible evidence coefficients do not depend on
its labels. Regress the signed contributions on both pooled logits without
accessing targets. This is linear removal, not statistical independence.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_channels import project
from _rars_counter2 import render
from _rars_gain import compare
from _rars_lab import View
from _rars_map import center
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import read, rescale, rotate


# ---- Remove all linearly recoverable components
def exclude(parts: Tensor, scores: Tensor, order: Tensor, by_class: bool) -> Tensor:
    """Estimate the response of all factors to the two scores on held-context observations only."""
    k, c = len(order), parts.size(1)
    out = torch.empty_like(parts)
    full = torch.arange(k, device=order.device)
    a, b = order.tensor_split(2)
    for fit, dest in ((a, a), (b, b), (full, slice(k, None))):
        x = scores[fit].double()
        y = parts[fit].double()
        mx, my = x.mean(0), y.mean(0)
        x, y = x - mx, y - my
        eval_x = scores[dest].double()-mx
        if by_class:
            x = x.flatten(1)
            eval_x = eval_x.flatten(1)
            y = y.flatten(1)
        else:
            x, y = x.flatten(0, 1), y.flatten(0, 1)
            eval_x = eval_x.flatten(0, 1)
        gram = x.T @ x
        beta = torch.linalg.pinv(gram, hermitian=True, rtol=1.e-7) @ (x.T @ y)
        estimate = (eval_x @ beta).view(-1, c, parts.shape[-1])
        out[dest] = (parts[dest]-my-estimate).float()
    return center(out)


def messages(
    v: View, y: Tensor, p: Tensor, q: Tensor, parts: Tensor, sizes: list[int], order: Tensor, mode: str
) -> dict:
    """Fix the first-layer class basis and distinguish pooling, orthogonal content, and energy."""
    target = v.mapping[y]
    pi = F.one_hot(target, v.c).float().mean(0)
    obs = project(v, parts, p)
    p, q = v.project(p), v.project(q)
    base = render(v, target, "center")
    base = base-base.mean(0)
    ref = (.5*(p+q)-pi) @ base
    def log(t: Tensor) -> Tensor:
        return t.clamp_min(1.e-5).log()
    mean = rescale((.5*(log(p)+log(q))-log(pi)) @ base, ref, order)
    data = torch.stack((center(log(p)), center(log(q))), 2)
    compact = torch.stack([z.sum(2) for z in obs.split(sizes, 2)], 2)
    opts = {"main": .5*mean}
    for tag, features in (("group", compact), ("fine", obs)):
        groups = {"full": features, "simple": features-features.mean(2, keepdim=True),
                  "orth": exclude(features, data, order, False), "joint": exclude(features, data, order, True)}
        for key, vals in groups.items():
            residual = rescale(rotate(vals, base, mode, 325), ref, order)
            opts[tag+"_"+key] = .25*residual
            opts[tag+"_"+key+"_more"] = .5*residual
            opts[tag+"_"+key+"_both"] = .5*mean+.25*residual
            opts[tag+"_"+key+"_weak"] = .25*(mean+residual)
    return opts


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Use the same fields for each late control even if the direct response is projected out."""
    bank = inputs(args, idx, data)
    z, parts, widths, order = read(data, args.source[0])
    t = signal(args.args[0], args, idx, data, bank, vs[0])
    labels, ids = data["labels"], data["ids"]
    shift = prior(labels, ids, z.size(1))
    p, q = [(w-shift).softmax(1) for w in (z, t)]
    frame = args.args[1] if len(args.args)>1 else "roll"
    scores, corr = Counter(), 0.
    for v in vs:
        corr = corr + prior(v.y, ids, v.c)[v.mapping]
        for key, update in messages(v, labels[ids], p, q, parts, widths, order, frame).items():
            scores[key] += v.forward(update[None])[:, v.mapping]
    out = compare(data, z, t, corr, raw, scores)
    return {key: z for key, z in out.items() if key.split("/")[0] in ("avg", "fit", "mid", "only")}
