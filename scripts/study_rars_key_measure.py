"""Per-view evidence switches for the key mass study on A800.

    bash scripts/run_rars_key_measure.sh qkbal first
    bash scripts/run_rars_key_measure.sh qkbalb repeat
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
import _rars_rei_recipe as recipe
from _rars_lab import View
from _rars_latin import soft
from _rars_key_measure import MODES, NO_WRITE, kernel, weights
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment


# ---- Every readout receives exactly the same reference branches
def study(args: argparse.Namespace, idx: int, data: dict, model: torch.nn.Module, vs: list[View], raw: Tensor) -> dict:
    """Compute paired input and output interventions before loading any outcomes."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    vs = ordered_views(vs, data, model, raw)
    augment(data, idx, args.name, args.args[1], parts)
    source, = args.source
    if source != "GC+NV+EBH+R:sqrt":
        raise ValueError(source)
    design = list(read(*parts, source.split(":")[0], "both"))
    scores = recipe.calibrate(y, u, order, design)
    meta, k = data["meta"], len(ids)
    notes = dict(mask={}, neural=sum(v["neural"] for v in data["views"]))
    mass = weights(data["x"], labels, ids, meta["seed"], True, notes)
    field = recipe.categorical(labels, y, scores, order)
    states = {name: [] for name in ("off", *MODES)}
    for v in vs:
        bias = prior(v.y, ids, v.c)
        states["off"].append(v.forward()+bias)
        delta = recipe.update(v.h[0], field)
        for name in MODES:
            with kernel(name, mass, notes["mask"]):
                value = v.forward(None if name in NO_WRITE else delta[None])
            states[name].append(value+bias)
    out = {}
    for mode, terms in states.items():
        out[f"{source}/only/{mode}"] = sum(s[:, v.mapping] for v, s in zip(vs, terms, strict=True))
    late = soft(vs, states["off"], scores.logits[k:], recipe.CLASS_WEIGHT)
    old = soft(vs, states["old"], scores.logits[k:], recipe.CLASS_WEIGHT)
    for mode in MODES:
        value = soft(vs, states[mode], scores.logits[k:], recipe.CLASS_WEIGHT)
        out[f"{source}/shallow/{mode}"] = scores.logits[k:]
        for label, val in (("late", late), ("60", value), ("fixed_output", value), ("fixed_write", old)):
            out[f"{source}/{label}/{mode}"] = val
    torch.save(dict(notes=notes, views=len(vs), key=meta["key"], ids=ids.cpu(), seed=meta["seed"],
                    trial=meta["trial"]), lab.RUNS / args.name / f"{idx}.pt")
    return out


if __name__ == "__main__":
    probe.STUDIES.update(key_measure="study_rars_key_measure")
    lab.main()
