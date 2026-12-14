"""Per-view evidence switches for the target group matching study on A800.

    bash scripts/run_rars_group_transport.sh qgtra first
    bash scripts/run_rars_group_transport.sh qgtrab repeat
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
from _rars_group_transport import propagate, summarize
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
    field = recipe.categorical(labels, y, scores, order)
    if not torch.equal(y, labels[ids]):
        raise ValueError("Changed class assignments")
    logits, info = {}, []
    for v in vs:
        shift = prior(v.y, ids, v.c)
        step = recipe.update(v.h[0], field)
        off = torch.cat((v.active, v.h[:, k:]), 1)
        on = (off.float()+step[None]).to(off.dtype)

        def finish(x: Tensor) -> Tensor:
            return x[0, k:, :v.c].float()/v.temperature

        with torch.autocast("cuda"):
            arms, record = propagate(v.pred, off, on, y, meta["seed"], True, finish)
        info.append(record)
        for name, delta in (("off", None), ("old", step[None])):
            if not torch.equal(arms[name], v.forward(delta)):
                raise ValueError(("Natural trajectory changed", name))
        for name, value in arms.items():
            logits.setdefault(name, []).append(value+shift)
    out = {}
    for arm, terms in logits.items():
        if len(terms) != len(vs):
            raise ValueError("Missing view")
        out[f"{source}/only/{arm}"] = sum(s[:, v.mapping] for v, s in zip(vs, terms, strict=True))
        out[f"{source}/60/{arm}"] = soft(vs, terms, scores.logits[len(ids):], recipe.CLASS_WEIGHT)
    trace = [summarize(p, data["actual"], True) for p in info]
    torch.save(dict(views=trace, key=meta["key"], seed=meta["seed"], ids=ids.cpu(), trial=meta["trial"]),
               lab.RUNS / args.name / f"{idx}.pt")
    return out


if __name__ == "__main__":
    probe.STUDIES.update(group_transport="study_rars_group_transport")
    lab.main()
