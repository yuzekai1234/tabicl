"""Likelihood priors under calibrated tree observations, training-only panels.

On A800, through study_rars_scope.py with mode anchor or blend. Each mapping
is applied to both fit and receiver rows. Inference requires no query labels,
and a query's prediction is independent of the other query observations.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

import _rars_value_fit as model
from _rars_evidence_transform import regularize
from _rars_lab import View
from _rars_latin import soft
from _rars_quota import prior
from study_rars_scope import heads


# ---- Perturb the prior on the slope, keeping the likelihood unchanged
@contextmanager
def center(target: tuple[float, float]) -> Iterator[None]:
    """Shift a ridge centered at zero to one centered on a tree forecast."""
    def solve(x: Tensor, y: Tensor, weights: Tensor, bias: Tensor, penalty: float) -> Tensor:
        if x.size(-1) < 2:
            raise ValueError("Missing forest")
        c = len(bias)
        truth = F.one_hot(y, c).float()
        coef = x.new_zeros(c + x.size(2))
        anchor = torch.zeros_like(coef)
        anchor[-2:] = x.new_tensor(target)
        grid = x.new_tensor([1., .5, .25, .125, 0.])
        data = truth * weights[:, None]
        batch = max(1, model.MAX_CELLS // (c * len(grid)))
        for _ in range(6):
            grad, hess = model._derivatives(x, truth, weights, bias + coef[:c], coef[c:])
            hess.diagonal().add_(penalty)
            step = torch.linalg.solve_ex(hess, grad + penalty * (coef - anchor)).result
            choices = coef[:, None] - step[:, None] * grid
            loss = .5 * penalty * (choices - anchor[:, None]).square().sum(0)
            for start in range(0, len(y), batch):
                r = slice(start, start+batch)
                trial = bias[:, None] + choices[:c] + x[r] @ choices[c:]
                loss -= (data[r, :, None] * trial.log_softmax(1)).sum((0, 1))
            coef = choices.index_select(1, loss.argmin().reshape(1)).flatten()
        return coef

    with patch.object(model, "_newton", solve):
        yield


def anchor(
    vs: list[View], labels: Tensor, ids: Tensor, u: Tensor, order: Tensor, design: tuple,
) -> dict:
    """Test a pretrained-unaware prior on the tree channels, and global effective sample sizes."""
    groups = [regularize(d, "base_root") for d in design]
    results = {}
    raw = heads(vs, labels, ids, order, None)
    for suffix, anchor in (("zero", (0., 0.)), ("cat", (1., 0.)), ("half", (.5, 0.)),
                           ("mean", (.5, .5)), ("small", (.25, .25)), ("forest", (0., .5))):
        with center(anchor):
            for penalty in (4, 16):
                r = model.pooled(labels[ids], u, order, *groups, penalty=penalty)
                written = heads(vs, labels, ids, order, r)
                for name, logits in (("off", raw), ("on", written)):
                    results[f"60/{suffix}{penalty}_{name}"] = soft(vs, logits, r.logits[len(ids):], .6)
    return results


def blend(
    vs: list[View], labels: Tensor, ids: Tensor, u: Tensor, order: Tensor, design: tuple,
) -> dict:
    """Separate fusion strength, intercept correction and calibration."""
    groups = [regularize(d, "base_root") for d in design]
    results = {}
    r = model.pooled(labels[ids], u, order, *groups)
    score = r.logits[len(ids):]
    shift = [prior(v.y, ids, v.c) for v in vs]
    k, c = len(ids), score.size(1)
    # Only training counts and observed measurement dimension define the shrinkage.
    mass = (torch.bincount(labels, minlength=c).float()+1.).log()
    mass = mass - mass.mean()
    d = sum(x.size(2) for x in groups[0]) + c - 1
    alpha = 1. / (1. + d / k)
    freq = (torch.bincount(labels, minlength=c) + 1.) / (len(labels) + c)
    neff = len(labels) * (1. - freq.square().sum())
    beta = 1. / (1. + d / neff)
    for name, state in (("off", None), ("on", r)):
        logits = heads(vs, labels, ids, order, state)
        for w in (40, 50, 55, 60, 65, 70, 75, 80):
            results[f"{w}/{name}"] = soft(vs, logits, score, w / 100.)
        pooled = results[f"60/{name}"]
        for t in (80, 90, 95, 105, 110, 120):
            results[f"60/{name}_scale{t}"] = pooled * (t/100.)
            result = soft(vs, [v + (t/100. - 1.) * a for v, a in zip(logits, shift)], score, .6)
            results[f"60/{name}_prior{t}"] = result
        for tag, amount in (("number", alpha), ("variance", beta), ("average", .5 * (1.+beta))):
            shrink = mass + amount * (score - mass)
            results[f"60/{name}_{tag}"] = soft(vs, logits, shrink, .6)
            results[f"60/{name}_{tag}_both"] = mass + amount * (pooled - mass)
            weight = (.6 * amount) / (.6 * amount + .4)
            results[f"60/{name}_{tag}_weight"] = soft(vs, logits, score, weight)
    return results
