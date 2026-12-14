"""A common readout from fewer sufficient statistic families, with and without regrouping.

    bash scripts/run_rars_lab.sh families1 4 families --panel bins1 --evidence bbank1 \
        --source GNCELBR --args branch1.last+E branch1.last

Regrouping after calibration is a pure message change. Fitting after regrouping
also changes the group penalty. Both use the same real IDs and class map.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_joint_fit import group, solve
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import evidence, separate
from _rars_probe import inputs
from _rars_quota import prior


# ---- Shared interface across all label alphabets
def heads(vs: list[View], ids: Tensor) -> list[Tensor]:
    """Get the deep-only control with the same population offset as the treatment."""
    return [v.forward()+prior(v.y, ids, v.c) for v in vs]


def compare(
    vs: list[View],
    labels: Tensor,
    ids: Tensor,
    z: Tensor,
    groups: Tensor,
    order: Tensor,
    baseline: list[Tensor],
    detail: bool = False,
) -> dict:
    """Evaluate a strict intervention with a strong fixed weighted conditional readout."""
    p = (z-prior(labels, ids, z.size(1))).softmax(1)
    logits = {"off": baseline, "on": []}
    for v in vs:
        common, contrast, *_ = separate(v, labels[ids], p, groups, order)
        change = .25*(common+contrast)
        adj = prior(v.y, ids, v.c)
        logits["on"].append(v.forward(change[None])+adj)
        if detail:
            logits.setdefault("common", []).append(v.forward(.25*common[None])+adj)
            logits.setdefault("factor", []).append(v.forward(.25*contrast[None])+adj)
    q = z[len(ids):]
    out = {"alone": q}
    for key, scores in logits.items():
        out["only/"+key] = sum(s[:, v.mapping] for v, s in zip(vs, scores))
        for w in (50, 60):
            out[f"{w}/"+key] = soft(vs, scores, q, w*.01)
    return out


# ---- Regroup before or after fitting
def variants(block: dict, tree: Tensor, truth: Tensor, count: Tensor, order: Tensor) -> dict:
    """Factor out the role of the number of coordinates in each prior."""
    pattern = "GNCELBR"
    z, m = solve([block[c] for c in pattern], truth, count, order, tree, .5, 4., 0.)
    out = {"original": (z, m)}
    for name, layout in (("four", ["GC", "NR", "ELB"]), ("pair", [pattern]), ("core", ["GC", "ELB", "R"]),
                         ("class", ["GC", "B", "R"]), ("nog", ["C", "NR", "EB"]), ("cells", ["GC", "NR", "B"]),
                         ("nor", ["GC", "N", "ELB"]), ("clean", ["GC", "N", "B"]), ("axis", ["GC", "NR", "EL"]),
                         ("geometry", ["GC", "NR"]), ("tables", ["ELB"])):
        if len("".join(layout)) == len(pattern):
            move = [m[:, :, [pattern.index(s) for s in t]].sum(2) for t in layout]+[m[:, :, -1]]
            out[name+"_post"] = z, torch.stack(move, 2)
        groups = [torch.cat([block[s] for s in family], 2) for family in layout]
        out[name] = solve(groups, truth, count, order, tree, .5, 4., 0.)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Use the same encoder and baseline for all contrasts."""
    bank = inputs(args, idx, data)
    blocks, count, order, y, ids = group(data, args.source[0])
    block = dict(zip(args.source[0], blocks))
    out = {}
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    base = heads(vs, ids)
    for source in args.args:
        tree = evidence(source, args, idx, data, bank, vs[0])
        for name, (z, m) in variants(block, tree, y[ids], count, order).items():
            detail = name in ("four", "four_post", "original")
            for tag, score in compare(vs, y, ids, z, m, order, base, detail).items():
                out[source.split(".")[-1]+"/"+name+"/"+tag] = score
    return out
