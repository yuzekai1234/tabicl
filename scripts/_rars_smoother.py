"""Direct, subtractive and matched value corrections using a single probability field.

    bash scripts/run_rars_lab.sh filter1 4 smoother --panel bins1 --evidence bbank1 \
        --source GNCERB --args branch1.last+E

This is an in-context comparison, not a pre-context correction. The last
block is included as a diagnostic and may approximate late voting.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_control import correction, forms
from _rars_cycle import predict
from _rars_families import heads
from _rars_joint_fit import group, solve
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import evidence, separate
from _rars_population import context, select
from _rars_probe import inputs
from _rars_quota import prior


# ---- Within-head ablations
def smooth(v: View, ids: Tensor, labels: Tensor, p: Tensor, m: Tensor, order: Tensor) -> dict:
    """Keep the scalar field and class centroid map unchanged apart from interventions."""
    truth = labels[ids]
    options = forms(v, truth, p, m, order)
    common, detail, *_ = separate(v, truth, p, m, order)
    change = .25*(common+detail)[None]
    scores = {"entry": v.forward(change)}
    for layers in ((0,), (0, 4, 8), (6, 7, 8), (7, 8, 9), (8, 9, 10), (9, 10, 11), (9,), (10,), (11,)):
        for gain in (.5, 1.):
            with correction(v, options["prob"], layers, gain/len(layers)):
                scores[f"entry_{layers[0]}-{layers[-1]}_{gain}"] = v.forward(change)
    layers = (8, 9, 10)
    for source in ("prob", "log", "detail"):
        for option in ("difference", "add", "remove"):
            for strength in (.5, 1.) if option=="difference" else (.5,):
                with correction(v, options[source], layers, strength/len(layers), option):
                    scores[f"{source}_{option}_{strength}"] = v.forward()
                with correction(v, options[source], layers, strength/len(layers), option):
                    scores[f"both_{source}_{option}_{strength}"] = v.forward(change)
    return scores


# ---- A single fixed likelihood
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare no-late-vote probabilities and maintained direct mixtures at equal weights."""
    labels, ids = data["labels"], data["ids"]
    if len(args.args)==1:
        bank = inputs(args, idx, data)
        blocks, count, order, *_ = group(data, args.source[0])
        tree = evidence(args.args[0], args, idx, data, bank, vs[0])
        z, m = solve(blocks, labels[ids], count, order, tree, .5, 4., 0.)
    else:
        u, y, order, a, b, n = context(data, args.args[0], idx)
        z, m = predict(y, u, order, *select(a, b, n, args.source[0], args.args[1]))["average"]
    if len(vs)>1:
        vs = encoding(vs, data, model, z, "sparse")
    p = (z-prior(labels, ids, z.size(1))).softmax(1)
    results = {"off": heads(vs, ids)}
    for v in vs:
        adj = prior(v.y, ids, v.c)
        for name, score in smooth(v, ids, labels, p, m, order).items():
            results.setdefault(name, []).append(score+adj)
    out = {}
    for name, scores in results.items():
        out["only/"+name] = sum(s[:, v.mapping] for v, s in zip(vs, scores))
        for w in (50, 60):
            out[f"{w}/"+name] = soft(vs, scores, z[len(ids):], .01*w)
    return out
