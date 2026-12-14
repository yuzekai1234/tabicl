"""Fixed fusion switches for the unchanged and revised query readout study on A800.

    bash scripts/run_rars_refit_weights.sh qrweight first
    bash scripts/run_rars_refit_weights.sh qrweightb repeat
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
from _rars_evidence_transform import regularize
from _rars_paired_refit import _score
from _rars_value_fit import Readout
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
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
    data_c = paired(args.panel, idx, meta["key"], meta["trial"], ids, len(labels), None)
    if data_c["seed"] != meta["seed"] or data_c["assigned"] != meta["assigned"]:
        raise ValueError("Unexpected calibration observation")
    shifts = [prior(v.y, ids, v.c) for v in vs]
    off = [v.forward()+bias for v, bias in zip(vs, shifts, strict=True)]
    k = len(ids)
    active, held, whole = [regularize(g, "base_root") for g in design]
    enlarged = regularize([g.to(y.device) for g in data_c["values"]], "base_root")
    logits, contribution = _score("paired", y, u, order, active, held, whole, enlarged)
    new = Readout(torch.cat((old.logits[:k], logits)), torch.cat((old.parts[:k], contribution)))
    out = {}
    branches = {"off": off}
    for name, score in (("old", old), ("paired", new)):
        field = recipe.categorical(labels, y, score, order)
        branches[name] = [v.forward(recipe.update(v.h[0], field)[None])+shift
                          for v, shift in zip(vs, shifts, strict=True)]
    for branch, terms in branches.items():
        out[f"{source}/only/{branch}"] = sum(s[:, v.mapping] for v, s in zip(vs, terms, strict=True))
        for label, readout in (("old", old), ("paired", new)):
            for weight in (60, 70, 80):
                value = soft(vs, terms, readout.logits[k:], weight/100.)
                out[f"{source}/{weight}/{label}/{branch}"] = value
    if len(out) != 21:
        raise ValueError("Missing endpoint")
    return out


if __name__ == "__main__":
    probe.STUDIES.update(refit_weights="study_rars_refit_weights")
    lab.main()
