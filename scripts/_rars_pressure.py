"""Stress test a strong direct field without re-estimating it inside treatment arms.

    bash scripts/run_rars_lab.sh pressure1 4 pressure --source GNCELBR --args branch1.last+E \
        --panel bins1 --evidence bbank1

Use the same sparse code and soft decoder for both arms. Hold all source
features, class codes, intercepts, priors and the output mixing fraction fixed.
A separate, label-free Gram diagnostic characterizes the frozen model's change.
"""

from __future__ import annotations

import argparse
import json

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_joint_fit import group, solve
from _rars_lab import RUNS, View
from _rars_latin import encoding, soft
from _rars_law import evidence, separate
from _rars_map import center
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import rescale, rotate


# ---- Mechanism controls
def residualize(z: Tensor, x: Tensor, order: Tensor) -> Tensor:
    """Remove the linear projection onto all digit score contrasts within support folds."""
    k = len(order)
    out = torch.empty_like(x)
    for rows, dst in [(b, b) for b in order.tensor_split(2)]+[(order, slice(k, None))]:
        mu, v = z[rows].mean(0), x[rows].mean(0)
        a = z[rows].double()-mu
        b = (x[rows]-v).flatten(1).double()
        w = (torch.linalg.pinv(a, rtol=1.e-5) @ b).float()
        out[dst] = x[dst]-v-((z[dst]-mu) @ w).reshape_as(x[dst])
    return out


def changes(
    v: View, truth: Tensor, p: Tensor, parts: Tensor, order: Tensor,
) -> dict:
    """Separate direction, identity, supervision and redundant channel information."""
    mean, factor, m, base, ref = separate(v, truth, p, parts, order)
    q = v.project(p)
    z = center(q.clamp_min(.0001).log())
    x = residualize(z, m, order)
    extra = rescale(rotate(x, base, "walsh", 0), ref, order)
    mixed = mean+factor
    gen = torch.Generator(device=p.device).manual_seed(257)
    permutation = torch.arange(len(p), device=p.device)
    conditional = permutation.clone()
    for rows in order.tensor_split(2):
        permutation[rows] = rows[torch.randperm(len(rows), device=p.device, generator=gen)]
        for j in range(v.c):
            idx = rows[v.mapping[truth[rows]]==j]
            conditional[idx] = idx[torch.randperm(len(idx), device=p.device, generator=gen)]
    active = mixed.clone()
    active[v.k:] = 0.
    query = mixed.clone()
    query[:v.k] = 0.
    amp = rescale(mean, mixed, order)
    gaussian = torch.randn(mixed.shape, device=p.device, generator=gen)
    noise = F.normalize(gaussian, dim=1)*mixed.norm(dim=1, keepdim=True)
    # The very same orthogonal coordinate change at A and Q.
    shuffle = torch.randperm(mixed.size(1), device=p.device, generator=gen)
    return {"both": mixed, "common": mean, "factor": factor, "norm": amp, "orth": extra,
            "orth_both": mean+extra, "reverse": -mixed, "rotation": mixed[:, shuffle],
            "shuffled": mixed[permutation], "conditional": mixed[conditional],
            "query": query, "support": active, "noise": noise,
            "small": .5*mixed, "large": 2.*mixed, "boost": 2.*mean+factor,
            "focus": mean+2.*factor, "random_basis": mean+rescale(rotate(m, base, "isotropic", 431), ref, order)}


def geometry(base: Tensor, revised: Tensor, read: Tensor) -> list:
    """Summarize possible logit reweighting after evaluation. This never influences a prediction."""
    a, b, c = [center(t.double()).flatten() for t in (base, revised, read)]
    vectors = torch.stack((b-a, c-a, a))
    return ((vectors @ vectors.T)/len(a)).cpu().tolist()


def controls(vs: list[View], y: Tensor, ids: Tensor, z: Tensor, terms: Tensor, order: Tensor) -> tuple:
    """Obtain paired outcomes including deliberately mismatched message controls."""
    p = (z-prior(y, ids, z.size(1))).softmax(1)
    head = {}
    for v in vs:
        shift = prior(v.y, ids, v.c)
        head.setdefault("off", []).append(v.forward()+shift)
        for name, u in changes(v, y[ids], p, terms, order).items():
            head.setdefault(name, []).append(v.forward(.25*u[None])+shift)
    q = z[len(ids):]
    out = {"alone": q}
    for name, scores in head.items():
        deep = sum(s[:, v.mapping] for s, v in zip(scores, vs))
        out["only/"+name] = deep
        if name in ("off", "both", "common", "factor", "boost", "orth_both"):
            levels = (25, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90)
        else:
            levels = (50, 60)
        for level in levels:
            w = level*.01
            out[f"{level}/"+name] = soft(vs, scores, q, w)
            if name in ("off", "both"):
                out[f"prob{level}/"+name] = deep.softmax(1).lerp(q.softmax(1), w).clamp_min(1.e-14).log()
                out[f"plain{level}/"+name] = deep.lerp(q, w)
    gram = {name: geometry(out["only/off"], out["only/"+name], q)
            for name in ("both", "common", "factor", "orth", "orth_both", "boost", "rotation")}
    return out, gram


# ---- Same label code and read throughout a paired intervention
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Do not use any query outcome to choose a basis or update a coefficient."""
    bank = inputs(args, idx, data)
    blocks, count, order, y, ids = group(data, args.source[0])
    tree = evidence(args.args[0], args, idx, data, bank, vs[0])
    z, parts = solve(blocks, y[ids], count, order, tree, .5, 4., 0.)
    if len(vs)>1:
        vs = encoding(vs, data, model, z, "sparse")
    predictions, gram = controls(vs, y, ids, z, parts, order)
    record = dict(id=idx, suite=data["meta"]["suite"], dataset=data["meta"]["dataset"], grams=gram)
    with (RUNS / args.name / f"geometry_{args.worker}.jsonl").open("a") as fp:
        fp.write(json.dumps(record, allow_nan=False)+"\n")
    return predictions
