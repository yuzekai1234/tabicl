"""Estimate residuals using support rows without their own direct label input on A800.

    bash scripts/run_rars_unlabeled.sh qself first
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
import _rars_rei_recipe as recipe
from _rars_unlabeled import candidates, paired_input
from _rars_lab import View
from _rars_latin import soft
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment


# ---- Preserve the frozen support vocabulary, sequence, precision and prediction rule
CFG = SimpleNamespace(ROW_CONFIG=SimpleNamespace(use_amp=True), ICL_CONFIG=SimpleNamespace(use_amp=True))


def study(args: argparse.Namespace, idx: int, data: dict, model: torch.nn.Module, vs: list[View], raw: Tensor) -> dict:
    """Vary only the representation used for the residual fit."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    vs = ordered_views(vs, data, model, raw)
    augment(data, idx, args.name, args.args[1], parts)
    source, = args.source
    if source != "GC+NV+EBH+R:sqrt":
        raise ValueError(source)
    design = list(read(*parts, source.split(":")[0], "both"))
    scores = recipe.calibrate(y, u, order, design)
    field = recipe.categorical(labels, y, scores, order)
    k = len(ids)
    x = torch.cat((data["x"][ids], data["query"]))
    records, costs, terms = [], [], {}
    for v in vs:
        native, neutral, bill = paired_input(model, CFG, x, v.y[ids], "first")
        if not torch.equal(native, v.h):
            raise ValueError("Changed cached representation")
        costs.append(bill)
        shift = prior(v.y, ids, v.c)
        terms.setdefault("off", []).append(v.forward()+shift)
        records.append(dict(input_shift=float((neutral.float()-v.h[0, :k]).norm()/v.h[0, :k].float().norm())))
        for name, delta in candidates(v.h[0], neutral, field, recipe.LAMBDA):
            if not torch.isfinite(delta).all() or len(delta) != len(x):
                raise ValueError("Invalid candidate")
            if name == "old":
                baseline = delta
            if name == "paired":
                records[-1].update(support=float((delta[:k]-baseline[:k]).norm()),
                                   query=float((delta[k:]-baseline[k:]).norm()), norm=float(baseline.norm()))
            terms.setdefault(name, []).append(v.forward(delta[None])+shift)
    out = {}
    for name, values in terms.items():
        out[source+"/only/"+name] = sum(s[:, v.mapping] for s, v in zip(values, vs, strict=True))
        out[source+"/60/"+name] = soft(vs, values, scores.logits[k:], recipe.CLASS_WEIGHT)
    meta = data["meta"]
    torch.save(dict(costs=costs, key=meta["key"], ids=ids.cpu(), seed=meta["seed"], trial=meta["trial"],
                    records=records), lab.RUNS / args.name / f"{idx}.pt")
    return out


if __name__ == "__main__":
    probe.STUDIES.update(unlabeled="study_rars_unlabeled")
    lab.main()
