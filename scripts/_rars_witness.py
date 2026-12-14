"""Write the discrepancy of a kernel selected to compress the class-conditional measures.

    bash scripts/run_rars_lab.sh witness1 4 witness --panel bins1 --evidence bbank1 --source bmarg1.GNCELBR \
        --args bbank1.CEA

Compare a shared scalar score, omitted vs visible kernel likelihood,
their matched-prior difference and a context-dependent spread. The new
coordinates get their own strong output-only control. For a visible
receiver, kernel references in A exclude the entire receiving half.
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
from _rars_gain import mixture
from _rars_lab import View
from _rars_map import center, distance, support
from _rars_probe import inputs
from _rars_quota import prior
from _rars_transport import _codes
from _rars_unpool import rescale, rotate


# ---- Conditional empirical kernel mass on two disjoint support populations
def codes(x: Tensor, q: Tensor, seed: int, dim: int = 128) -> Tensor:
    """Same eight-bin sketch as selection. Bin edges and ranks are from training only."""
    n, d = x.shape
    ref = x.T.contiguous().sort(1).values
    val = q.T.contiguous()
    a = torch.searchsorted(ref, val)
    b = torch.searchsorted(ref, val, right=True)
    ords = ((a+b).float().T/n-1.) * (3./d)**.5
    key = ((ords*(d/3.)**.5 + 1.)*4).long().clamp(0, 7)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    h = torch.randn(d, 8, dim, generator=gen, device=x.device)
    out = x.new_zeros(len(q), dim)
    chunk = max(1, 2**22//(len(q)*dim))
    for j in range(0, d, chunk):
        u = key[:, j:j+chunk]
        out += h[j:j+chunk][torch.arange(u.shape[1], device=x.device), u].sum(1)
    return out/((dim*d)**.5)


def field(x: Tensor, y: Tensor, query: Tensor, c: int) -> tuple:
    """Return raw conditional feature means and smoothed log mass ratios on a geometric scale."""
    rng = torch.Generator(device=x.device).manual_seed(719)
    ids = torch.randperm(len(y), generator=rng, device=x.device)[:8192]
    hot = F.one_hot(y[ids], c).float()
    counts = hot.sum(0)
    pi = (counts+.5)/(len(hot)+.5*c)
    out, raw = [], []
    for q in query.split(768):
        d = distance(q, x[ids])
        values = []
        for m in (.5, 2., 8., 32.):
            mass = (-m*d).exp() @ hot
            if m == .5:
                raw.append(center(mass/counts.clamp_min(1.)))
            values.append(center((1. + mass/pi).log()))
        out.append(torch.stack(values, 2))
    return torch.cat(raw), torch.cat(out)


def contrast(data: dict, q: Tensor, c: int, order: Tensor, kind: str) -> tuple:
    """A and Q remain independent of every other query."""
    x, ids, y = data["x"], data["ids"], data["labels"]
    seed = data["meta"]["seed"]
    if kind == "axis":
        phi = _codes(x, seed)
        target = torch.cat((phi[ids], codes(x, data["query"], seed)))
    else:
        m, s = x.mean(0), x.std(0).clamp_min(.01)
        phi, target = [((z-m)/s).clamp(-3., 3.)/x.size(1)**.5 for z in (x, q)]
    k = len(ids)
    other = torch.ones(len(y), device=x.device, dtype=torch.bool)
    other[ids] = False
    raw, u = field(phi[other], y[other], target, c)
    base, v = torch.empty_like(raw), torch.empty_like(u)
    a, b = order.tensor_split(2)
    for fit, dst in ((a, b), (b, a), (order, slice(k, None))):
        base[dst], v[dst] = field(phi[ids[fit]], y[ids[fit]], target[dst], c)
    return raw-base, u, v


# ---- Differential and absolute kernel evidence
def messages(
    v: View, y: Tensor, order: Tensor, p: Tensor, q: Tensor, discrepancy: Tensor, u: Tensor, a: Tensor,
) -> dict:
    """Assign one value coordinate map to each bandwidth while respecting digit marginals."""
    labels = v.mapping[y]
    base = render(v, labels, "center")
    base = base-base.mean(0)
    pi = F.one_hot(labels, v.c).float().mean(0)
    mass = (p+q)*.5
    truth = project(v, discrepancy[..., None], mass)[..., 0]
    omitted, active = [project(v, z, mass) for z in (u, a)]
    r, s = v.project(p), v.project(q)
    ref = (.5*(r+s)-pi) @ base
    def log(t: Tensor) -> Tensor:
        return t.clamp_min(.0001).log()
    main = .5*rescale((.5*(log(r)+log(s))-log(pi)) @ base, ref, order)
    ans = {"main": main}
    for name, arr in (("omitted", omitted), ("active", active), ("witness", omitted-active)):
        vec = rescale(rotate(arr, base, "roll", 123), ref, order)
        shared = rescale(arr.sum(2) @ base, ref, order)
        ans[name] = .25*vec
        ans[name+"_both"] = main + .25*vec
        ans[name+"_sum"] = main + .25*shared
        ans[name+"_minus"] = main - .25*shared
    small = rescale(truth @ base, ref, order)
    ans["exact"] = .25*small
    ans["exact_both"] = main+.25*small
    return ans


def _expanded(fields: Tensor, y: Tensor, total: Tensor, ridge: float, offset: bool) -> Tensor:
    p, c = fields.shape[2], fields.shape[1]
    prior = (total.float()+.5).log()
    prior = prior-prior.mean()
    w = fields.new_zeros(p)
    w[:2] = .5
    x = fields-fields.mean(1, keepdim=True)-prior[:, None]
    if offset:
        x = torch.cat((x, prior.expand(len(x), -1)[..., None]), dim=2)
        w = torch.cat((w, w.new_zeros(1)))
    target = F.one_hot(y, c).float()
    importance = (total/target.sum(0).clamp_min(1))[y]
    importance /= importance.mean()
    origin = w
    ident = torch.eye(len(w), device=w.device)
    design = x[:len(y)]
    for _ in range(8):
        prob = (prior + design @ w).softmax(1)
        grad = design.flatten(0, 1).T @ ((prob-target)*importance[:, None]).flatten()
        centered = design-(design*prob[..., None]).sum(1, keepdim=True)
        fisher = centered.flatten(0, 1).T @ (centered*(importance[:, None]*prob)[..., None]).flatten(0, 1)
        step = torch.linalg.solve(fisher+ridge*ident, grad+ridge*(w-origin))
        w = (w - step.clamp(-.5, .5)).clamp(-.5, 2.5)
    return prior + x[len(y):] @ w


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """All extra scalar coordinates can also be used directly at output."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    _, _, target, c, _, _, order, y, ids = support(data)
    field_name = args.args[1] if len(args.args)>1 else "axis"
    delta, u, a = contrast(data, target, c, order, field_name)
    prior_y = prior(y, ids, c)
    p, q = [(s-prior_y).softmax(1) for s in (z, t)]
    scores, adj = Counter(), 0.
    for v in vs:
        adj = adj + prior(v.y, ids, v.c)[v.mapping]
        for key, move in messages(v, y[ids], order, p, q, delta, u, a).items():
            scores[key] += v.forward(move[None])[:, v.mapping]
    avg = mixture(data, z, t)["bias"]
    count = torch.bincount(y, minlength=c)
    b = (count+.5).log()
    pair = torch.stack((z, t), 2)
    extras = torch.cat((u, a, delta[..., None]), 2)
    extras = extras/extras[:len(ids)].std((0, 1)).clamp_min(.01)
    design = torch.cat((pair, extras+b[:, None]), 2)
    more = _expanded(design, y[ids], count, 4., True)
    reg = _expanded(design, y[ids], count, 32., True)
    out = {}
    for name, d in {"off": raw, **scores}.items():
        deep = d+adj
        out["deep/"+name] = deep
        out["mid/"+name] = deep.lerp(avg, .5)
        out["fit/"+name] = deep.lerp(avg, .6)
        out["reg/"+name] = deep.lerp(reg, .6)
        out["wide/"+name] = deep.lerp(more, .6)
    return out
