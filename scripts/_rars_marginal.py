"""Adaptive conditional likelihood over one and two observed coordinates.

    bash scripts/run_rars_lab.sh mixbox1 8 marginal --source GNCELBR --args cut1.CEA --panel half1 --evidence hbank1

All split points, support scores, pooling weights and interactions are estimated
inside U. A provides independent labels for the final cross-fitted read only.
"""

from __future__ import annotations

import argparse
from itertools import combinations

import torch
from torch import Tensor

from _rars_accum import _boxes
from _rars_balance import signal
from _rars_energy import terms
from _rars_lab import RUNS, View
from _rars_map import center, support
from _rars_probe import inputs
from _rars_tangent_kernel import _kernel, measure
from _rars_tune import calibrate


# ---- Leave-one-out scores for conditional histograms
def mass(x: Tensor, y: Tensor, slots: int, c: int) -> Tensor:
    """Build independent histograms with identical class smoothing."""
    out = torch.zeros((len(x), slots*c), device=y.device)
    out.scatter_add_(1, x*c+y, torch.ones_like(x, dtype=torch.float32))
    return out.view(len(x), slots, c)


def utility(x: Tensor, y: Tensor, slots: int, c: int, strength: float) -> Tensor:
    """Compare smoothed empirical accuracy in log space to a held-out class prior."""
    base = (torch.bincount(y, minlength=c)[y]-.5)/(len(y)-1.+.5*c)
    rows = mass(x, y, slots, c)
    hits = rows.flatten(1).gather(1, x*c+y) - 1.
    total = rows.sum(-1).gather(1, x) - 1.
    return (((hits+strength*base)/(total+strength))/base).log().mean(1)


def rank_codes(x: Tensor, dst: Tensor, y: Tensor, c: int, bins: int = 16) -> tuple:
    """Choose one partition per coordinate. Exact tie codes use the smallest partition that separates them."""
    n = len(x)
    ref = x.T.contiguous().sort(1).values
    values = torch.cat((x, dst)).T.contiguous()
    l = torch.searchsorted(ref, values)
    r = torch.searchsorted(ref, values, right=True)
    levels = torch.cat((torch.zeros_like(l[:, :1]), (ref[:, 1:] != ref[:, :-1]).long().cumsum(1)), 1)
    best = torch.full((len(ref),), -1.e9, device=y.device)
    choice = torch.zeros_like(l)
    for cap in (2, 4, 8, bins, 0):
        if cap:
            keys = ((l+r)*cap//(2*n)).clamp_max(cap-1)
        else:
            keys = levels.gather(1, l.clamp_max(n-1)).clamp_max(bins-1).masked_fill(l == r, bins)
        val = utility(keys[:, :n], y, bins+1, c, 4.)
        if not cap:
            val = val.masked_fill(levels[:, -1] >= bins, -1.e8)
        choice = torch.where((val > best)[:, None], keys, choice)
        best = torch.maximum(best, val)
    return choice, best


def likelihood(codes: Tensor, y: Tensor, c: int, slots: int, strength: float) -> Tensor:
    """Conditional class log likelihood, invariant to adding a common class offset."""
    n = len(y)
    hist = mass(codes[:, :n], y, slots, c)
    raw = hist.gather(1, codes[:, n:, None].expand(-1, -1, c))
    prior = (torch.bincount(y, minlength=c).float()+.5)/(n+.5*c)
    return center((raw/prior + strength).log().permute(1, 2, 0))


def interactions(x: Tensor, y: Tensor, dst: Tensor, c: int, seed: int) -> dict:
    """Rank interactions by excess log likelihood over their stronger constituent."""
    n = len(y)
    keys, gain = rank_codes(x, dst, y, c)
    keep = torch.argsort(gain, descending=True, stable=True)[:24]
    top = keys[keep]
    terms = []
    for block in keys.split(max(1, 2**22//(len(dst)*c)), 0):
        terms.append(likelihood(block, y, c, 17, 4.).sum(-1))
    marginal = likelihood(top, y, c, 17, 4.)
    weak = likelihood(top, y, c, 17, .5)
    weights = gain[keep].clamp_min(0.).sqrt()
    sums = [torch.stack(terms).sum(0), marginal.sum(2), weak.sum(2), marginal @ weights, weak @ weights]
    order = torch.randperm(n, generator=torch.Generator(device=y.device).manual_seed(seed), device=y.device)[:8192]
    comb = torch.tensor(list(combinations(range(len(keep)), 2)), device=x.device, dtype=torch.long).reshape(-1, 2)
    if not len(comb):
        low = marginal
        high = torch.zeros_like(low)
    else:
        obs = top[:, order]
        value = utility(obs, y[order], 17, c, 4.)
        gains = []
        for first, last in (parts.T for parts in comb.split(48)):
            u = utility(obs[first]*17+obs[last], y[order], 289, c, 4.)
            gains.append(u - torch.maximum(value[first], value[last]))
        scores = torch.cat(gains)
        chosen = torch.argsort(scores, descending=True, stable=True)[:16]
        i, j = comb[chosen].T
        joint = likelihood(top[i]*17+top[j], y, c, 289, 4.)
        diff = joint - marginal[..., i] - marginal[..., j]
        sums.extend((joint.sum(-1), diff.sum(-1), diff @ scores[chosen].clamp_min(0.).sqrt()))
        low, high = joint, diff
    a = torch.stack(sums, 2)
    return {"A": a, "I": high, "J": low, "U": marginal[..., :8],
            "T": torch.cat((a, marginal[..., :8], high[..., :8]), 2)}


# ---- Matched empirical readouts
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Inspect whether a shared conditional mass term can replace the low-order catalogue."""
    x, y, q, c, _, _, order, labels, ids = support(data)
    seed = data["meta"]["seed"]
    fields = terms(x, y, q, c, seed, set("GNCEL"))
    fields.update(_boxes(x, y, q, c))
    fields.update(interactions(x, y, q, c, seed))
    fields.update(_kernel(x, y, q, c, "hybrid"))
    patterns = ("GNCELBR", "GNCR", "GNCELBRA", "GNCELBRT", "GNCRT", "GNCRA", "GNCRF",
                "GNCRFA", "GNCRAUJ", "GNCRAUI", "RPT", "RT", "GCRT", "GNCELBT")
    bank = inputs(args, idx, data)
    versions = {}
    for pattern in patterns:
        design = torch.cat([fields[k] for k in pattern], 2)
        versions[pattern] = calibrate(design, labels[ids], torch.bincount(y, minlength=c), order, adjustment="norm")
    torch.save(dict(**versions, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    out = {}
    for target in args.args:
        t = signal(target, args, idx, data, bank, vs[0])
        for label, z in versions.items():
            out[label + "/alone"] = z[len(ids):]
            for key, val in measure(vs, data, raw, z, t).items():
                out[f"{label}/{target}/{key}"] = val
    return out
