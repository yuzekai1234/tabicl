"""Per-view evidence switches for the query refit study on A800.

    bash scripts/run_rars_paired_refit.sh qrefit first
    bash scripts/run_rars_paired_refit.sh qrefitb repeat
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
from _rars_paired_refit import candidates
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from study_rars_block_reads import _path
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment
from study_rars_paired_refit import paired


# ---- All query paths share the same unmodified and original injected trajectories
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
    old = recipe.calibrate(y, u, order, design)
    meta = data["meta"]
    earlier = _path(args.panel, idx)
    block = torch.load(earlier, weights_only=True, mmap=True, map_location="cpu") if earlier.is_file() else None
    data_c = paired(args.panel, idx, meta["key"], meta["trial"], ids, len(labels), block)
    if data_c["seed"] != meta["seed"] or data_c["assigned"] != meta["assigned"]:
        raise ValueError("Unexpected calibration observation")
    shifts = [prior(v.y, ids, v.c) for v in vs]
    off = [v.forward()+bias for v, bias in zip(vs, shifts, strict=True)]
    out, work, k = {}, {}, len(ids)
    branch, support = [], []
    out[source+"/only/off"] = sum(s[:, v.mapping] for v, s in zip(vs, off, strict=True))
    for mode, scores in candidates(y, u, order, design, data_c["values"], old, work):
        field = recipe.categorical(labels, y, scores, order)
        terms = []
        for j, (v, bias) in enumerate(zip(vs, shifts, strict=True)):
            d = recipe.update(v.h[0], field)
            if mode == "old":
                support.append(d[:k].clone())
            if not torch.equal(support[j], d[:k]):
                raise ValueError("Query calibration changed a support token")
            terms.append(v.forward(d[None])+bias)
        if mode == "old":
            branch = terms
        out[f"{source}/only/{mode}"] = sum(s[:, v.mapping] for v, s in zip(vs, terms, strict=True))
        out[f"{source}/shallow/{mode}"] = scores.logits[k:]
        for label, deep, target in (("late", off, scores), ("60", terms, scores),
                                    ("fixed_output", terms, old), ("fixed_write", branch, scores)):
            out[f"{source}/{label}/{mode}"] = soft(vs, deep, target.logits[k:], recipe.CLASS_WEIGHT)
    torch.save(dict(meter=work, views=len(vs), key=meta["key"], trial=meta["trial"], seed=meta["seed"],
                    subsets=data_c["subsets"], ids=ids.cpu()), lab.RUNS / args.name / f"{idx}.pt")
    return out


if __name__ == "__main__":
    probe.STUDIES.update(paired_refit="study_rars_refit_class")
    lab.main()
