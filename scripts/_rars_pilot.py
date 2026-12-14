"""Training-only split of K as a stringent upper control for the late fusion mechanism.

    bash scripts/run_rars_lab.sh pilot1 4 pilot --panel half1 --evidence hbank1 --source jac1.GNCELBR --args cut1.CEA

A more expensive comparison. The only additional model calls use subsets
of the very same K active rows as train and held-out inputs. This is not
a one-pass method. Every probe is charged to the corresponding arm.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace

import torch
from torch import Tensor

from _rars_balance import signal
from _rars_expert import _newton
from _rars_gain import compare
from _rars_lab import RUNS, View
from _rars_map import center, support
from _rars_probe import inputs
from _rars_quota import prior
from _rars_spread import new_view
from _rars_tangent_kernel import simple
from _selective_neural_flops import NeuralSpec


# ---- Separate check within K without passing a held label to the check model
def evaluate(data: dict, model, vs: list[View], fit: Tensor, check: Tensor) -> tuple:
    """Predict visible targets as fresh unlabeled rows, recoding only the designated support."""
    x, y, ids = data["x"], data["labels"], data["ids"]
    design = torch.cat((x[ids[fit]], x[ids[check]]))
    estimate = 0.
    for v in vs:
        proxy = replace(v, k=len(fit))
        new = new_view(model, proxy, design, v.mapping, ids[fit], y)
        estimate = estimate + (new.forward()+prior(v.y, ids[fit], v.c))[:, v.mapping]
    count = NeuralSpec.read(model).count(len(fit), len(check), x.shape[1])
    return estimate, sum(count.values())*len(vs)


def prepare(data: dict, model, vs: list[View], order: Tensor) -> dict:
    """Trade off audit size and cost using only ordered halves of the same K rows."""
    a, b = order.tensor_split(2)
    out = {}
    for limit in (128, 512, 2048):
        if limit != 128 and len(a) <= limit//4:
            out[limit] = out[limit//4]
            continue
        checks = []
        for fit, held in ((a, b), (b, a)):
            held = held[:limit]
            z, bill = evaluate(data, model, vs, fit[:limit], held)
            checks.append((held, z, bill))
        out[limit] = checks
    return out


# ---- Fit once with unmodified logits, apply the same coefficients to both arms
def weights(src: Tensor, y: Tensor, counts: Tensor, ridge: float, mode: str) -> Tensor:
    """Shrink to a fixed 40/30/30 reference. No negative coefficient or post-write adaptation."""
    c = len(counts)
    x = center(src)
    m = x.size(2)
    mass = (counts/torch.bincount(y, minlength=c).clamp_min(1))[y]
    mass /= mass.mean()
    base = x.new_full((m,), .6/(m-1))
    base[0] = .4
    prior = (counts+.5).log()
    init = x @ base
    if mode == "share":
        slope = (x[:, :, 0]-x[:, :, 1:].mean(2))[..., None]
        delta = _newton(slope, y, init, mass, ridge)
        scale = (base[0]+delta).clamp(.05, .95)
        result = torch.cat((scale, (1.-scale).expand(m-1)/(m-1), x.new_zeros(1)))
    else:
        if mode == "relative":
            design = x-prior[:, None]+prior.mean()
        else:
            design = x
        raw = base + _newton(design, y, init, mass, ridge)
        learned = raw.clamp(.02, 2.)
        bias = 1.-learned.sum() if mode == "relative" else x.new_tensor(0.)
        result = torch.cat((learned, bias[None]))
    return result


def adaptive(
    y: Tensor, data: dict, checks: dict, shallow: Tensor, options: dict, names: tuple = ("share", "relative", "direct"),
) -> tuple:
    """Measure one-shot and symmetric cross-estimates and regularization sensitivity."""
    counts = torch.bincount(y, minlength=shallow.shape[1]).float()
    ids = data["ids"]
    prior = (counts+.5).log()
    records, out = {}, {}
    for limit, records_by_fold in checks.items():
        for both in (1, 2):
            held, pred, bill = zip(*records_by_fold[:both])
            held = torch.cat(held)
            fit = torch.cat((torch.cat(pred)[..., None], shallow[held]), -1)
            target = y[ids[held]]
            for mode in names:
                for ridge in (4., 32.):
                    w = weights(fit, target, counts, ridge, mode)
                    tag = f"{limit}_{both}/{mode}{int(ridge)}"
                    constant = (shallow[len(ids):] @ w[1:-1]) + prior*w[-1]
                    records[tag] = dict(coeff=w, bill=sum(bill))
                    for name, logits in options.items():
                        out[tag+"/"+name] = w[0]*logits+constant
    return out, records


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """No test outcomes or additional distinct support cases appear in the calibration set."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    _, _, _, c, _, _, order, y, ids = support(data)
    checks = prepare(data, model, vs, order)
    shift = prior(y, ids, c)
    pred, adj = 0., 0.
    for v in vs:
        adj = adj + prior(v.y, ids, v.c)[v.mapping]
        pred = pred + v.forward(simple(v, y[ids], z, t, shift))[:, v.mapping]
    out = compare(data, z, t, adj, raw, {"on": pred})
    options = {"off": raw+adj, "on": pred+adj}
    scores, info = adaptive(y, data, checks, torch.stack((z, t), 2), options)
    torch.save(dict(checks=checks, info=info, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    return {**out, **scores}
