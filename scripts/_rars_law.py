"""Compare one calibrated evidence law at a fixed matched strength across selection and readout recipes.

    bash scripts/run_rars_lab.sh field1 4 law --panel half1 --evidence hbank1 --source GNCELBR \
        --args CE C tree1.last tree1.last+E

Only the uncalibrated tree observations are included in this model. No outer
learner sees the posterior before fusion. Treat the whole scalar z as known to
the direct arm. Decompose the same z, no extra information source for writing.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_channels import project
from _rars_counter2 import render
from _rars_joint_fit import group, observation, solve
from _rars_lab import View
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import rescale, rotate


# ---- Context-matched readout and score contributions
def evidence(
    src: str, args: argparse.Namespace, idx: int, data: dict, bank: dict, v: View,
) -> Tensor:
    """Keep each calibration fold free of channels fitted to its labels."""
    pieces = []
    for name in src.split("+"):
        if name not in ("C", "E", "CE") and not name.endswith(".last"):
            raise ValueError(name)
        pieces.append(observation(data, bank, v, name, args, idx))
    return torch.cat(pieces, 2)


def separate(v: View, target: Tensor, p: Tensor, parts: Tensor, order: Tensor) -> tuple:
    """Separate a common response, a centered factor residual and the associated unscaled field."""
    key = v.mapping[target]
    g = v.project(p)
    m = project(v, parts, p)
    pi = F.one_hot(key, v.c).float().mean(0)
    base = render(v, key, "center")
    base = base-base.mean(0)
    ref = (g-pi) @ base
    lifted = (g.clamp_min(.0001).log()-pi.clamp_min(.0001).log()) @ base
    mean = rescale(lifted, ref, order)
    summands = m-m.mean(-1, keepdim=True)
    residual = rescale(rotate(summands, base, "walsh", 123), ref, order)
    return mean, residual, summands, base, ref


def controls(
    vs: list[View], y: Tensor, ids: Tensor, z: Tensor, parts: Tensor, order: Tensor, raw: Tensor, full: bool = False,
) -> dict:
    """Quarter-strength common and contrast channels and a direct-only grid."""
    pred = Counter()
    shift = prior(y, ids, z.size(1))
    p = (z-shift).softmax(1)
    adj = 0.
    for v in vs:
        adj = adj + prior(v.y, ids, v.c)[v.mapping]
        mean, resid, factors, base, ref = separate(v, y[ids], p, parts, order)
        both = .25*(mean+resid)
        options = {"common": .25*mean, "factor": .25*resid, "both": both}
        if full:
            uniform = rescale(rotate(factors, base, "isotropic", 123), ref, order)
            mix = rescale(rotate(factors.roll(1, 2), base, "walsh", 123), ref, order)
            options.update({"iso": .25*(mean+uniform), "roll": .25*(mean+mix), "boost": .25*mean+.5*resid})
        for name, u in options.items():
            pred[name] += v.forward(u[None])[:, v.mapping]
    out = {"alone": z[len(ids):]}
    for name, u in {"off": raw, **pred}.items():
        deep = u+adj
        out["deep/"+name] = deep
        for weight in (40, 50, 55, 60, 70):
            out[f"{weight}/"+name] = deep.lerp(out["alone"], .01*weight)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Report exact raw and calibrated controls for the supplied subfamilies."""
    bank = inputs(args, idx, data)
    pattern = "".join(sorted(set("".join(args.source))))
    blocks, count, order, y, ids = group(data, pattern)
    components = dict(zip(pattern, blocks))
    out = {}
    for src in args.args:
        tree = evidence(src, args, idx, data, bank, vs[0])
        for labels in args.source:
            blocks = [components[s] for s in labels]
            z, parts = solve(blocks, y[ids], count, order, tree, .5, 4., 0.)
            key = labels+"_"+src.split(".")[-1]
            scores = controls(vs, y, ids, z, parts, order, raw, len(args.source)==1)
            for tag, val in scores.items():
                out[key+"/"+tag] = val
    return out
