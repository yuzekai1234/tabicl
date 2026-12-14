"""One likelihood-ratio estimate for an omitted empirical field with optional partition coordinates.

    bash scripts/run_rars_lab.sh prior1 8 expert --source fac1 --args C CF T F
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_consensus import single
from _rars_counter2 import render, write
from _rars_factor import fitted
from _rars_lab import RUNS, View
from _rars_probe import inputs
from _rars_tune import calibrate


# Adapted from _anchor_fold._newton. Here each row has a different prior logit vector.
def _newton(x: Tensor, labels: Tensor, offset: Tensor, importance: Tensor, penalty: float) -> Tensor:
    """Six ridge Newton steps with class propensity weights and a batched line search."""
    p = x.size(2)
    target = F.one_hot(labels, offset.shape[1]).float()
    z = offset
    w = x.new_zeros(p)
    ridge = torch.eye(p, device=x.device) * penalty
    fractions = x.new_tensor([1., .5, .25, .125, 0.])
    for _ in range(6):
        prob = (z + x @ w).softmax(1)
        error = (prob - target) * importance[:, None]
        grad = torch.einsum("ncp,nc->p", x, error) + penalty * w
        centered = x - (prob[..., None] * x).sum(1, keepdim=True)
        hess = centered.flatten(0, 1).T @ (centered * (prob * importance[:, None])[..., None]).flatten(0, 1)
        step = torch.linalg.solve_ex(hess + ridge, grad).result
        options = w[:, None] - step[:, None] * fractions
        logp = (z[..., None] + x @ options).log_softmax(1)
        loss = -(logp * (target * importance[:, None])[..., None]).sum((0, 1))
        loss += .5 * penalty * options.square().sum(0)
        w = options.index_select(1, loss.argmin().reshape(1)).flatten()
    return w


# ---- One common ridge objective, a prior score and local contrasts
def learn(
    t: Tensor, y: Tensor, counts: Tensor, order: Tensor, base: Tensor, mass: float, penalty: float = 24.
) -> Tensor:
    """Fit class offsets and shrink evidence coefficients toward a given base measure."""
    k, c = len(order), len(counts)
    out = t.new_empty(t.shape[:2])
    for fit, dest in ((order[:k//2], order[k//2:]), (order[k//2:], order[:k//2]),
                      (order, slice(k, None))):
        visible = y[fit]
        hist = torch.bincount(visible, minlength=c)
        prior = counts.float() + hist * (k / len(fit))
        weights = (prior / hist.clamp_min(1))[visible]
        weights = weights / weights.mean()
        offset = (prior + 1.).log()
        offset = (1.-mass)*offset + mass*base
        basis = torch.eye(c, device=t.device) - 1./c
        mu = t[fit].mean(0)
        scale = t[fit].var(0).mean(0).sqrt().clamp_min(.1)
        x = torch.cat((basis.expand(len(fit), -1, -1), (t[fit]-mu)/scale), 2)
        coeff = _newton(x, visible, offset[fit], weights, penalty)
        out[dest] = offset[dest] + basis @ coeff[:c] + (t[dest]-mu) @ (coeff[c:]/scale)
    return out


def pattern(bank: dict, key: str, k: int) -> Tensor:
    """U-only probabilities. The J comparator has an additional full refit for Q only."""
    if key in ("C", "F", "CF", "T", "TE", "J"):
        return torch.stack([single(bank, c, k) for c in key], -1)
    if key == "B":
        return bank["u"][:, :, :2]
    raise ValueError(key)


def evaluate_readouts(t: Tensor, y: Tensor, counts: Tensor, order: Tensor, votes: Tensor) -> dict:
    """Cross-fit all training rows of the calibrated profile."""
    b = votes - votes.mean(1, keepdim=True)
    extended = torch.cat((t, b), 2)
    ref = votes.softmax(1).mean(2).clamp_min(1.e-8).log()
    return {"flat": calibrate(extended, y, counts, order, adjustment="norm"),
            "peer": learn(extended, y, counts, order, ref, 1.),
            "mid": learn(extended, y, counts, order, ref, .5),
            "head": learn(extended, y, counts, order, ref, .5, 96.)}


def compare(vs: list[View], y: Tensor, raw: Tensor, posterior: dict, z: Tensor, coordinates: Tensor) -> dict:
    """Separate writing one collapsed estimate and keeping the component barycenter."""
    mean = coordinates.softmax(1).mean(2)
    prior = (mean + z.softmax(1)) * .5
    out = {}
    candidates = Counter()
    for v in vs:
        target = v.mapping[y]
        basis = render(v, target, "center")
        for name, p in {"consensus": prior, "component": z.softmax(1),
                        **{k: o.softmax(1) for k, o in posterior.items()}}.items():
            update = write(basis, v.project(p), target)
            candidates[name] += v.forward(.5*update)[:, v.mapping]
    k = len(y)
    average = .5 * (coordinates.mean(2) + z)
    for tag, ref in {**posterior, "avg": average}.items():
        out[f"{tag}/alone"] = ref[k:]
        for key in ("off", "consensus", "component", tag):
            pred = raw if key == "off" else candidates.get(key)
            if pred is not None:
                out["only/"+key] = pred
                out[f"{tag}/half/{key}"] = pred.lerp(ref[k:], .5)
                out[f"{tag}/two/{key}"] = pred.lerp(ref[k:], 2./3.)
                out[f"{tag}/v/{key}"] = pred.lerp(ref[k:], .75 if len(vs)>1 else .5)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """The J peer is used in direct controls only, to avoid stacking dependent calibration folds."""
    t, y, counts, order, z = fitted(args, idx, data)
    bank = inputs(args, idx, data)
    archive = {}
    out = {}
    for key in args.args:
        if key == "J":
            raise ValueError("J has separate calibration folds")
        votes = pattern(bank, key, len(y))
        solved = evaluate_readouts(t, y, counts, order, votes)
        archive.update({f"{key}_{name}": p for name, p in solved.items()})
        out.update({f"{key}/{label}": val for label, val in compare(vs, y, raw, solved, z, votes).items()})
    torch.save(dict(**archive, key=data["meta"]["key"], assigned=data["meta"]["assigned"]), RUNS / args.name / f"{idx}.pt")
    return out
