"""Test which part of a fold-averaged likelihood should be communicated to the frozen context.

    bash scripts/run_rars_lab.sh junction1 4 junction --panel bins1 --evidence bbank1 \
        --source GNCELBR --args population1 cat

Use half active-calibrated and half population-calibrated measurements for every
output, changing only the information flow before native ICL. A difference between
estimates changes sign with the order of the two populations and vanishes when they agree.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_channels import project
from _rars_cycle import predict
from _rars_families import heads
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import separate
from _rars_map import center
from _rars_population import context, select
from _rars_pressure import residualize
from _rars_quota import prior
from _rars_unpool import rescale, rotate


# ---- Which channels are needed before the first attention?
def signals(v: View, truth: Tensor, shift: Tensor, order: Tensor, outcomes: dict) -> dict[str, Tensor]:
    """Ablate the component of each intervention, including purely zero-sum channels."""
    z, m = outcomes["average"]
    a, ma = outcomes["usual"]
    b, mb = outcomes["cycle_all"]
    p = (z-shift).softmax(1)
    mu, factor, detail, book, norm = separate(v, truth, p, m, order)
    x1, x2, *_ = separate(v, truth, (a-shift).softmax(1), ma, order)
    y1, y2, *_ = separate(v, truth, (b-shift).softmax(1), mb, order)
    both = mu+factor

    def lift(t: Tensor) -> Tensor:
        return rescale(rotate(t, book, "walsh", 123), norm, order)

    def scale(t: Tensor) -> Tensor:
        return rescale(t, norm, order)

    # raw difference, population-by-measurement interaction and cross-feature linear residual
    axis = center(v.project(p).clamp_min(1.e-5).log())
    da = project(v, (mb-ma)*.5, p)
    interaction = da-da.mean(2, keepdim=True)
    paired = project(v, torch.cat((ma, mb), 2), p)
    paired = paired-paired.mean(2, keepdim=True)
    diff = lift(da)
    total = scale(da.sum(2) @ book.roll(113, 1))
    orth = lift(residualize(axis, detail, order))
    two = lift(paired)
    cross = lift(interaction)
    independent = lift(residualize(axis, paired, order))
    return dict(
        both=both, active=x1+x2, population=y1+y2, common=mu, factor=factor, orth=orth, orth_all=mu+orth,
        contrast=diff, two=two, two_independent=independent, interaction=cross, tilt=total,
        active_res=mu+x2, pop_res=mu+y2, two_all=mu+two, no_linear=mu+independent,
        change=mu+diff, interaction_all=mu+cross, tilt_all=mu+total, less=.5*both,
        heavy=.5*mu+factor, plus=both+.5*diff, mixed=x1+y2, other=y1+x2,
        pop_mean=y1, active_mean=x1, pop_factor=y2, active_factor=x2,
    )


def views_and_scores(
    vs: list[View], labels: Tensor, ids: Tensor, order: Tensor, outcomes: dict, baseline: list[Tensor],
) -> dict:
    """Pair intervention logits with the exact same direct readout and class decoding."""
    z, _ = outcomes["average"]
    q = z[len(ids):]
    shift = prior(labels, ids, z.size(1))
    result, parts = {"alone": q}, {"off": baseline}
    for v in vs:
        adj = prior(v.y, ids, v.c)
        for name, change in signals(v, labels[ids], shift, order, outcomes).items():
            parts.setdefault(name, []).append(v.forward(.25*change[None])+adj)
    for name, scores in parts.items():
        result["only/"+name] = sum(s[:, v.mapping] for s, v in zip(scores, vs))
        levels = (35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90) if name in ("off", "both") else (50, 60)
        for w in levels:
            result[f"{w}/"+name] = soft(vs, scores, q, .01*w)
    return result


# ---- Fixed measured population
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare single and joint channels for one chosen population estimator."""
    u, y, order, a, b, n = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs)>1:
        vs = encoding(vs, data, model, raw, "sparse")
    baseline = heads(vs, ids)
    outcomes = predict(y, u, order, *select(a, b, n, args.source[0], args.args[1]))
    return views_and_scores(vs, labels, ids, order, outcomes, baseline)
