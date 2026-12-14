"""Cost-sensitive shrinkage for the same original-class U likelihood.

    bash scripts/run_rars_lab.sh risk1 8 risk --source GNCELBR --args CEA CE --panel half1 --evidence hbank1

All fits tilt the calibration loss only. Restore the population prior before
using any score in a likelihood product or writing an active-distribution contrast.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_accum import _boxes
from _rars_energy import terms
from _rars_lab import RUNS, View
from _rars_map import center, support
from _rars_post import _fit
from _rars_probe import inputs
from _rars_quota import prior
from _rars_reduce import heads
from _rars_tangent_kernel import _kernel, simple
from tabicl._model._anchor_fold import _newton


# ---- Estimate density ratios with tilted class counts
def calibrate(
    t: Tensor, labels: Tensor, counts: Tensor, order: Tensor, power: float, penalty: float = 24.,
) -> Tensor:
    """Train one multinomial contrast, report it with the original prior."""
    k, c = len(order), len(counts)
    basis = torch.eye(c, device=t.device) - 1./c
    a, b = order.tensor_split(2)
    ans = t.new_zeros(len(t), c)
    for fit, dest in ((a, b), (b, a), (torch.arange(k, device=t.device), slice(k, None))):
        observed = labels[fit]
        size = torch.bincount(observed, minlength=c)
        freq = counts.float() + size.float() * (k/len(fit))
        mass = freq.clamp_min(1.).pow(power)
        importance = (mass / size.clamp_min(1))[observed]
        importance /= importance.mean()
        offset = (freq+1.).log()
        offset -= offset.mean()
        scale = t[fit].var(0).mean(0).sqrt().clamp_min(.1)
        seen = t[fit]/scale
        loc = seen.mean(0)
        x = torch.cat((basis.expand(len(fit), -1, -1), seen-loc), 2)
        w = _newton(x, observed, power*offset, importance, penalty)
        ans[dest] = center(offset+basis @ w[:c]+(t[dest]/scale-loc) @ w[c:])
    return ans


def values(data: dict, pattern: str) -> dict:
    """Fix the measurement dictionary while varying only the proper loss."""
    x, y, q, c, _, _, order, labels, ids = support(data)
    s = terms(x, y, q, c, data["meta"]["seed"], set(pattern))
    s.update(_boxes(x, y, q, c))
    if "R" in pattern or "P" in pattern:
        s.update(_kernel(x, y, q, c, "hybrid"))
    design = torch.cat([s[k] for k in pattern], 2)
    cnt = torch.bincount(y, minlength=c)
    return {tag: calibrate(design, labels[ids], cnt, order, p)
            for tag, p in (("N", 1.), ("S", .5), ("B", 0.))}


def score(vs: list[View], data: dict, raw: Tensor, z: Tensor, t: Tensor) -> dict:
    """Use optional cost-sensitive OOF late calibration, never on held predictions of active rows."""
    ids, labels = data["ids"], data["labels"]
    c = z.size(1)
    shift = prior(labels, ids, c)
    on = sum(v.forward(simple(v, labels[ids], z, t, shift))[:, v.mapping] for v in vs)
    corr = sum(prior(v.y, ids, v.c)[v.mapping] for v in vs)
    n = torch.bincount(labels, minlength=c).float()
    fields = torch.stack((z, t), -1)
    pri = (n+.5).log()
    pri -= pri.mean()
    late = {"avg": fields[len(ids):].mean(-1)}
    for tag, power in (("N", 1.), ("S", .5), ("B", 0.)):
        freq = n.pow(power)
        cost = (freq+.5).log()
        cost -= cost.mean()
        alt = fields+(cost-pri)[:, None]
        late[tag] = _fit(alt, labels[ids], freq, 4., True) + (pri-cost)
    out = {}
    for key, pred in (("on", on), ("off", raw)):
        for method, shallow in late.items():
            out[f"{method}/{key}"] = (pred+corr).lerp(shallow, .6)
            if method in ("N", "S"):
                out[f"{method}50/{key}"] = (pred+corr).lerp(shallow, .5)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Recompute each branch from exactly the same uncalibrated likelihood observations."""
    bank = inputs(args, idx, data)
    source = values(data, args.source[0])
    peers = heads(bank, data, [s+t for s in args.args for t in ("", "1", "0")])
    torch.save(dict(**source, **peers, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    out = {}
    for name, left in source.items():
        for code, right in peers.items():
            if name == "B" and not code.endswith("0"):
                continue
            for key, value in score(vs, data, raw, left, right).items():
                out[f"{name}/{code}/{key}"] = value
    return out
