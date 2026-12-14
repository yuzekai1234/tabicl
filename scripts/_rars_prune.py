"""Assess simpler measurement sets inside the same two-population likelihood.

    bash scripts/run_rars_lab.sh prune1 4 prune --panel bins1 --evidence bbank1 \
        --source GNCERB GNCER GNCEB GCERB GCRB GNCF GCN GNR GCB CRB GNCRF GNCRB --args population1 cat both

An underscore-free pattern is an ordered list of measurement families.
Use a plus sign between bundles to regularize the channels as a single family.
Every ablation regenerates both calibrations, including the paired late control.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_value_fit import estimate
from _rars_families import compare, heads
from _rars_lab import View
from _rars_latin import encoding
from _rars_population import context


# ---- Only two estimates, with no alternative test trajectories
def read(a: dict, b: dict, n: dict, pattern: str, tree: str) -> tuple:
    """Return compatible observation groups, with an empty tree group for zero-tree fits."""
    features = list(pattern) if "+" not in pattern else pattern.split("+")
    before = {"cat": [0], "both": [0, 1], "ext": [1], "none": []}[tree]
    matrices = []
    for cache in (a, b, n):
        groups = [torch.cat([cache[key] for key in tag], 2) for tag in features]
        matrices.append(groups+[cache["T"][:, :, before]])
    return tuple(matrices)


def paired(
    y: Tensor,
    u: Tensor,
    order: Tensor,
    visible: list[Tensor],
    omitted: list[Tensor],
    whole: list[Tensor],
    penalty: float = 4.,
) -> tuple:
    """Two partially overlapping training distributions, with no feedback from the queried split."""
    k, c = len(y), visible[0].size(1)
    hist = torch.bincount(u, minlength=c)
    one, two = order.tensor_split(2)
    result = [visible[0].new_empty((len(visible[0]), c, len(visible))),
              visible[0].new_empty(len(visible[0]), c)]
    for fit, receive in ((one, two), (two, one), (order, slice(k, None))):
        target = y[fit]
        total = hist + torch.bincount(target, minlength=c)*(k/len(fit))
        x = [v[fit] for v in visible]
        dst = [v[receive] for v in visible]
        z1, m1 = estimate(x, target, total, dst, penalty)
        x2 = [torch.cat(pair) for pair in zip(omitted, x)]
        test = whole if isinstance(receive, slice) else dst
        z2, m2 = estimate(x2, torch.cat((u, target)), total, test, penalty)
        result[0][receive] = .5*(m1+m2)
        result[1][receive] = .5*(z1+z2)
    return result[1], result[0]


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Explore the performance/complexity boundary, not test-time model choice."""
    u, y, order, a, b, n = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    baseline = heads(vs, ids)
    out = {}
    for pattern in args.source:
        for tree in args.args[1:]:
            design = read(a, b, n, pattern, tree)
            z, parts = paired(y, u, order, *design)
            if tree == "none":
                parts = parts[:, :, :-1]
            for key, val in compare(vs, labels, ids, z, parts, order, baseline).items():
                out[pattern+"_"+tree+"/"+key] = val
    return out
