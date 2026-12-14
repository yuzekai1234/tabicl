"""Align the shallow row space with occupied or complementary native features.

    bash scripts/run_rars_lab.sh align1 4 cotangent --panel bins1 --evidence bbank1 \
        --source GNCERB --args population1 both

All projections are fit on active positions. Held-out anchors use their own
group of cross-fitted unlabeled measurements, external receivers use all A.
The direct predictor and decoder never change.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_families import heads
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import separate
from _rars_map import center
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from _rars_unpool import rescale
from _rars_value_fit import pooled


# ---- Row-space transport
def polar(cross: Tensor) -> Tensor:
    """Regularized partial isometry between feature coordinates and native directions."""
    gram = cross @ cross.T
    vals, mat = torch.linalg.eigh(gram)
    form = (vals.clamp_min(0)+.01*vals.mean().clamp_min(1.e-6)).rsqrt()
    return (mat*form) @ (mat.T @ cross)


def align(h: Tensor, t: Tensor, existing: Tensor, order: Tensor) -> dict:
    """Compare replacement, additive change and deflection into the complement."""
    k = len(order)
    out = {}
    for fit, dst in [(part, part) for part in order.tensor_split(2)]+[(order, slice(k, None))]:
        y = t-t[fit].mean(0)
        x = h-h[fit].mean(0)
        frame = polar(y[fit].T @ x[fit]/len(fit))
        lead = y @ frame
        occupied = (x @ frame.T) @ frame
        normal = existing-((existing @ frame.T) @ frame)
        a = occupied[fit].norm()/lead[fit].norm().clamp_min(1.e-6)
        values = {"lead": lead, "normal": normal, "shrink": -occupied,
                  "replace": a*lead-occupied, "move": a*lead-.5*occupied}
        for key, val in values.items():
            if key not in out:
                out[key] = torch.empty_like(x)
            out[key][dst] = val[dst]
    return out


def variants(v: View, truth: Tensor, p: Tensor, m: Tensor, order: Tensor) -> dict:
    """Assess whether the ideal basis should lie in or outside the hidden-label cross-covariance."""
    mu, rho, detail, _, ref = separate(v, truth, p, m, order)
    z = center(v.project(p).clamp_min(.0001).log())
    h = v.h[0].float()
    native = torch.cat((v.active[0], v.h[0, v.k:])).float()
    out = {"common": mu, "residual": rho, "both": mu+rho}
    for tag, source in (("raw", h), ("label", native)):
        a = align(source, z, mu, order)
        b = align(source, detail.flatten(1), rho, order)
        for key in a:
            common = rescale(a[key], ref, order)
            extra = rescale(b[key], ref, order)
            out[tag+"_"+key] = common+extra
            out[tag+"_"+key+"_common"] = common+rho
            out[tag+"_"+key+"_extra"] = mu+extra
            if key=="lead":
                out[tag+"_damp"] = mu+rho-.5*(common+extra)
                out[tag+"_orth"] = rescale(mu-common, ref, order)+rescale(rho-extra, ref, order)
    return out


# ---- Frozen native pass and identical direct law
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Transport the same cross-fitted evidence on both recipient populations."""
    u, y, order, a, b, n = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    fit = pooled(y, u, order, *read(a, b, n, args.source[0], args.args[1]))
    z, m = fit.logits, fit.parts
    if len(vs)>1:
        vs = encoding(vs, data, model, z, "sparse")
    p = (z-prior(labels, ids, z.size(1))).softmax(1)
    logits = {"off": heads(vs, ids)}
    for v in vs:
        adj = prior(v.y, ids, v.c)
        for name, delta in variants(v, y, p, m, order).items():
            logits.setdefault(name, []).append(v.forward(.25*delta[None])+adj)
    return {f"{w}/"+tag: soft(vs, view, z[len(ids):], w*.01)
            for tag, view in logits.items() for w in (50, 60, 70)}
