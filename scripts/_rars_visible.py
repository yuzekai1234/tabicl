"""Subtract the class response already predictable from the short context.

    bash scripts/run_rars_lab.sh visible1 4 visible --panel bins1 --evidence bbank1 \
        --source GNCELBR --args branch1.last+E

Estimate the visible kernel mean on other support folds only. Compare unwhitened
covariance, normalized L2 regression and nonlinear reference features. Always
give the full likelihood score to the late-only control at the same weight.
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
from _rars_honest import fold_outputs
from _rars_innovation_kernel import design, predict
from _rars_joint_fit import group
from _rars_lab import View
from _rars_law import evidence
from _rars_map import center
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import rotate


# ---- Cross-fitted projections
def readings(
    blocks: list[Tensor], y: Tensor, counts: Tensor, order: Tensor, nfold: int, even: bool = False,
) -> tuple:
    """Read all the grouped likelihood terms with K-fold receiver protection."""
    k = len(y)
    a, b, folds = fold_outputs(blocks, y, counts, order, nfold, even, 4.)
    u, v = estimate([x[:k] for x in blocks], y, counts+torch.bincount(y, minlength=len(counts)),
                    [x[k:] for x in blocks])
    return torch.cat((a, u)), torch.cat((b, v)), folds


def norm(a: Tensor, ref: Tensor, folds: list[Tensor]) -> Tensor:
    """Match RMS within each protected fold and use the support scale for external rows."""
    k = sum(map(len, folds))
    out = torch.empty_like(a)
    for rows in folds:
        out[rows] = a[rows]*(ref[rows].norm()/a[rows].norm().clamp_min(1.e-6)).clamp_max(1.e6)
    out[k:] = a[k:]*(ref[:k].norm()/a[:k].norm().clamp_min(1.e-6)).clamp_max(1.e6)
    return out


def context(x: Tensor, y: Tensor, folds: list[Tensor], ridge: bool) -> Tensor:
    """Translate the visible empirical joint moment into a preliminary class score."""
    k = len(y)
    out = x.new_zeros(len(x), y.size(1))
    for j in range(len(folds)+1):
        if j == len(folds):
            use, dest = torch.arange(k, device=x.device), slice(k, None)
        else:
            use = torch.cat([part for i, part in enumerate(folds) if i != j])
            dest = folds[j]
        kept = x[use]
        truth = y[use]-y[use].mean(0)
        if ridge:
            out[dest] = predict(kept, x[dest], truth, False)
        else:
            out[dest] = (x[dest]-kept.mean(0)) @ (kept.T @ truth)/len(kept)
    return out


def effects(v: View, y: Tensor, p: Tensor, pieces: Tensor, folds: list[Tensor]) -> tuple:
    """Obtain a measured contrast and residual in matched value coordinates."""
    labels = v.mapping[y]
    hot = F.one_hot(labels, v.c).float()
    base = render(v, labels, "center")
    base = base-base.mean(0)
    prior_p = hot.mean(0)
    prob = v.project(p)
    ref = (prob-prior_p) @ base
    ratio = center(prob.clamp_min(.0001).log()-prior_p.clamp_min(.0001).log())
    mean = norm(ratio @ base, ref, folds)
    term = project(v, pieces, p)
    res = norm(rotate(term-term.mean(2, keepdim=True), base, "walsh", 123), ref, folds)
    return hot, base, mean, res, ref


def changes(v: View, x: Tensor, y: Tensor, p: Tensor, pieces: Tensor, folds: list[Tensor]) -> dict:
    """Use the same zero-sum residual for the direct and the partially debiased mean."""
    hot, base, mean, res, ref = effects(v, y, p, pieces, folds)
    main = mean+res
    out = {"regular": main, "mean": mean, "factor": res}
    for name, arr in (("h", v.h[0].float()), ("x", x)):
        for kind in ("linear", "harmonic"):
            z = design(arr, v.k, kind)
            for ridge in (True, False):
                projected = context(z, hot, folds, ridge)
                subtraction = norm(projected @ base, ref, folds)
                tag = f"{name}/{kind}/"+("ridge" if ridge else "mean")
                out[tag] = main-.5*subtraction
                if kind == "harmonic":
                    out[tag+"_nores"] = mean-.5*subtraction
                    out[tag+"_unit"] = main-subtraction
                    out[tag+"_add"] = main+.5*subtraction
                if name == "h" and kind == "harmonic" and ridge:
                    support = subtraction.clone()
                    support[v.k:] = 0.
                    out["anchor"] = main-.5*support
                    out["queries"] = main-.5*(subtraction-support)
                    out["matched"] = norm(mean-.5*subtraction, ref, folds)+res
                    out["paired"] = norm(main-.5*subtraction, main, folds)
    return out


# ---- Frozen context and shared decoder
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Try positive and negative controls in the same full vocabulary."""
    bank = inputs(args, idx, data)
    groups, count, order, y, ids = group(data, args.source[0])
    tree = evidence(args.args[0], args, idx, data, bank, vs[0])
    z, parts, folds = readings(groups+[tree], y[ids], count, order, 4)
    p = (z-prior(y, ids, z.size(1))).softmax(1)
    x = torch.cat((data["x"][ids], data["query"])).float()
    pred, adj = Counter(), 0.
    for v in vs:
        adj = adj+prior(v.y, ids, v.c)[v.mapping]
        for name, delta in changes(v, x, y[ids], p, parts, folds).items():
            pred[name] += v.forward(.25*delta[None])[:, v.mapping]
    out = {}
    for name, logits in {"off": raw, **pred}.items():
        for w in (0, 50, 60):
            out[f"{w}/"+name] = (logits+adj).lerp(z[len(ids):], .01*w)
    return out
