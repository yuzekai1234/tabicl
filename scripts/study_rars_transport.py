"""Measure sensitivity to changing the reference population of a calibrated reader.

    RARS_LAB=study_rars_transport bash scripts/run_rars_lab.sh transport1 4 transport \
        --panel bins1 --args population1 shells1 --source GNCERB:both:dual GC+NV+EBH+R:cat

Internal development only. Every variant uses the same class priors, receiver
folds and honesty constraints. Query rows cannot update any normalization.
Each row can compare its own measurements made on two training populations.
"""

from __future__ import annotations

import argparse
from typing import Iterator

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import separate
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from _rars_value_fit import Readout, calibrate, estimate, importance, pooled
from study_rars_omission import augment


# ---- What happens when a calibrated channel is moved to the unthinned population?
def remeasure(
    y: Tensor, u: Tensor, order: Tensor, data: tuple, dual: bool,
) -> tuple[Readout, Tensor, Tensor, Tensor]:
    """Return the regular model and the change due only to extrapolation on N instead of U."""
    a, b, n = data
    k, c = len(y), a[0].size(1)
    if dual:
        pair = calibrate(y, u, order, *data)
        full = pair.combine()
        active = pair.active.parts[k:]
        pop = torch.bincount(torch.cat((u, y)), minlength=c)
        design = [torch.cat((v, t[:k])) for v, t in zip(b, a)]
        _, measured = estimate(design, torch.cat((u, y)), pop, [v[k:] for v in a])
        delta = .5 * (pair.population.parts[k:] - measured)
    else:
        full = pooled(y, u, order, *data)
        ids = y[order]
        pop = torch.bincount(torch.cat((ids, u)), minlength=c)
        weights = torch.cat((.5 * importance(ids, pop), .5 * importance(u, pop)))
        design = [torch.cat((v[order], t)) for v, t in zip(a, b)]
        _, measured = estimate(design, torch.cat((ids, u)), pop, [v[k:] for v in a], 4., weights)
        delta = full.parts[k:] - measured
        active = measured
    return full, delta, active, measured


def _mean_center(x: Tensor) -> Tensor:
    return x - x.mean(1, keepdim=True)


def candidates(
    model: Readout, diff: Tensor, slots: list[str], size: int, basic: bool,
) -> Iterator[tuple[str, Tensor, Tensor]]:
    """A fixed full-reference arm, matched reference and row-wise corrections."""
    z, m = model.logits, model.parts

    def update(change: Tensor) -> tuple[Tensor, Tensor]:
        new, groups = z.clone(), m.clone()
        groups[size:] += change
        new[size:] = _mean_center(z[size:] + change.sum(2))
        return new, groups

    yield "regular", z, m
    yield "matched", *update(-diff)
    yield "quarter", *update(-.5*diff)
    yield "whole", *update(diff)
    if not basic:
        for j, name in enumerate(slots):
            change = torch.zeros_like(diff)
            change[:, :, j] = -diff[:, :, j]
            yield "keep_" + name, *update(change)
    # Only OOF supports determine each message's plausible scale.
    variability = m[:size].var(0, unbiased=False).mean(0).sqrt().clamp_min(.01)
    magnitude = diff.square().mean(1, keepdim=True).sqrt()
    ratio = magnitude / variability
    for t in (.5, 1., 2.):
        r = ratio / t
        yield f"bounded{t}", *update(diff * ((1. + r.square()).rsqrt()-1.))
        if not basic:
            yield f"decay{t}", *update(-diff * (1.-(-r.square()).exp()))
    # Suppress pieces that substantially change sign or scale on current row.
    margin = diff.sum(2).square().mean(1, keepdim=True).sqrt().unsqueeze(2)
    yield "guard", *update(diff * ((1. + margin.square()).rsqrt() - 1.))
    yield "only_tree", *update(torch.cat((-diff[:, :, :-1], torch.zeros_like(diff[:, :, -1:])), 2))


# ---- Calibration and query-independent uncertainty estimates
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """No evaluation outcomes in this function."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    if any("V" in src or "H" in src for src in args.source):
        augment(data, idx, args.name, args.args[1], parts)
    result, marks = {}, {}
    shift = [prior(v.y, ids, v.c) for v in vs]
    frozen = [v.forward() + s for v, s in zip(vs, shift)]
    for source in args.source:
        spec, tree, *dual = source.split(":")
        sets = read(*parts, spec, tree)
        slots = (list(spec) if "+" not in spec else spec.split("+")) + ["tree"]
        calibrated, diff, active, matched = remeasure(y, u, order, sets, bool(dual))
        # Query summaries are written for the audit, never fed into prediction or rescaling.
        marks[source] = dict(groups=slots, active=active.mean(0).cpu(), matched=matched.mean(0).cpu(),
                             offset=diff.mean(0).cpu(), drift=diff.square().mean(0).sqrt().cpu(),
                             scale=calibrated.parts[:len(y)].std(0, unbiased=False).cpu(),
                             freq=torch.bincount(labels).cpu(), quota=torch.bincount(y).cpu())
        for name, z, m in candidates(calibrated, diff, slots, len(y), "basic" in args.args):
            p = (z-prior(labels, ids, z.size(1))).softmax(1)
            heads = []
            for v, correction in zip(vs, shift):
                a, b, *_ = separate(v, y, p, m, order)
                heads.append(v.forward(.25*(a+b)[None]) + correction)
            result[f"{source}/direct/{name}"] = z[len(y):]
            result[f"{source}/60/{name}_off"] = soft(vs, frozen, z[len(y):], .60)
            result[f"{source}/60/{name}_on"] = soft(vs, heads, z[len(y):], .60)
    torch.save(marks, lab.RUNS / args.name / f"{idx}.pt")
    return result


if __name__ == "__main__":
    probe.STUDIES.update(transport="study_rars_transport")
    lab.main()
