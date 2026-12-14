"""Learn one conditional field with cross-validation confined to the omitted support.

    bash scripts/run_rars_lab.sh cycle1 4 cycle --panel bins1 --evidence bbank1 \
        --source GNCELBR GNCRF --args branch1

A protected U read cannot see a single A label. Full recalibration for Q may
optionally see the A observations. Estimation on A remains cross-fitted.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_branch import trajectory
from _rars_expert import _newton
from _rars_lab import RUNS, View
from _rars_map import center, support
from _rars_orbit import paired
from _rars_rotate_read import extract


# ---- Cross-fitted fields
def tree_observations(data: dict, idx: int, run: str) -> tuple:
    """Pool training-internal out-of-fold observations from one learner."""
    x, u, q, c, _, _, _, y, ids = support(data)
    saved = torch.load(RUNS / run / f"{idx}.pt", weights_only=True, map_location=x.device)
    if any(saved[key] != data["meta"][key] for key in ("key", "assigned")):
        raise ValueError("Context mismatch")
    seed = data["meta"]["seed"]
    generator = torch.Generator(device=x.device).manual_seed(seed+707)
    folds = torch.randperm(len(u), generator=generator, device=x.device).tensor_split(3)
    z = q.new_empty(len(u), c, 3)
    for j, recv in enumerate(folds):
        keep = torch.cat([part for i, part in enumerate(folds) if i != j])
        z[recv] = trajectory(x[keep], u[keep], x[recv], c, 7, 320)
    return saved["old"], z, saved["path"][len(ids):]


def estimate(
    design: list[Tensor], target: Tensor, total: Tensor, test: list[Tensor], penalty: float = 4.,
) -> tuple[Tensor, Tensor]:
    """One regularized conditional likelihood. The last observation is a tree log probability."""
    c = len(total)
    counts = torch.bincount(target, minlength=c)
    weights = (total/counts.clamp_min(1))[target]
    weights = weights/weights.mean()
    bias = center((total.float()+1.).log()[None])[0]
    widths = [t.size(2) for t in design]
    columns = torch.cat([bias.new_full((w,), w**.5) for w in widths[:-1]])
    obs = torch.cat(design[:-1], 2)
    scale = obs.var(0).mean(0).sqrt().clamp_min(.1)*columns
    mu = obs.mean(0)
    labels = torch.eye(c, device=bias.device)-1./c
    x = torch.cat((labels.expand(len(target), -1, -1), (obs-mu)/scale, design[-1]-bias[:, None]), 2)
    w = _newton(x, target, bias.expand(len(target), -1), weights, penalty)
    tested = torch.cat(((torch.cat(test[:-1], 2)-mu)/scale, test[-1]-bias[:, None]), 2)
    factors = [value.sum(2) for value in (tested*w[c:]).split(widths, 2)]
    parts = torch.stack(factors, 2)
    z = center(bias+labels @ w[:c]+parts.sum(2))
    return z, parts


def predict(y: Tensor, u: Tensor, order: Tensor, a: list, b: list, n: list) -> dict:
    """All score groups are transferred to the same receiver and direct readout."""
    k, c = len(y), a[0].size(1)
    alone = torch.bincount(u, minlength=c)
    total = alone+torch.bincount(y, minlength=c)
    q = [torch.cat((t[k:], v)) for t, v in zip(a, n)]
    pure = estimate(b, u, alone, a)
    folds = order.tensor_split(2)
    results = {"onlyU": pure}
    for extra in (False, True):
        both = [torch.empty_like(v) for v in pure]
        for src, dst in ((folds[0], folds[1]), (folds[1], folds[0])):
            obs, truth = [t[src] for t in a], y[src]
            pop = alone + torch.bincount(truth, minlength=c)*(k/len(src))
            if extra:
                obs = [torch.cat((v, t)) for v, t in zip(b, obs)]
                truth = torch.cat((u, truth))
            score, parts = estimate(obs, truth, pop, [t[dst] for t in a])
            both[0][dst], both[1][dst] = score, parts
        truth = torch.cat((u, y)) if extra else y
        obs = [torch.cat((v, t[:k])) for v, t in zip(b, a)] if extra else [t[:k] for t in a]
        answers = estimate(obs, truth, total, q)
        for prefix, i in (("old", 0), ("all", 1)):
            key = ("cycle" if extra else "visible")+"_"+prefix
            val = [z.chunk(2)[i] for z in answers]
            results[key] = tuple(torch.cat((t[:k], v)) for t, v in zip(both, val))
            if extra:
                results["omitted_"+prefix] = tuple(torch.cat((t[:k], v)) for t, v in zip(pure, val))
    plain = results["visible_old"]
    # Refresh only the direct tree observation with the full training set.
    train = [t[:k] for t in a]
    fixed = estimate(train, y, total, [t[k:] for t in a[:-1]]+[n[-1]])
    results["usual"] = tuple(torch.cat((t[:k], v)) for t, v in zip(plain, fixed))
    results["average"] = tuple(.5*(t+v) for t, v in zip(results["usual"], results["cycle_all"]))
    return results


# ---- Main diagnostic
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Separate sharing of raw features, fit data, calibration and writeback."""
    u, y, order, observed, extra, whole = extract(data, set("".join(args.source)))
    a, b, n = tree_observations(data, idx, args.args[0])
    labels, ids = data["labels"], data["ids"]
    out, save = {}, {}
    for pattern in args.source:
        views = [[stats[s] for s in pattern]+[tree[:, :, -1:]]
                 for stats, tree in ((observed, a), (extra, b), (whole, n))]
        for mode, (z, parts) in predict(y, u, order, *views).items():
            tag = pattern+"_"+mode
            save[tag] = z
            for key, val in paired(vs, labels, ids, z, parts, order, raw).items():
                out[tag+"/"+key] = val
    torch.save(dict(**save, trees=b, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    return out
