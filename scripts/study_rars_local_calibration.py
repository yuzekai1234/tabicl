"""Per-view evidence switches for the conditional calibration study on A800.

    bash scripts/run_rars_local_calibration.sh qlocal first
    bash scripts/run_rars_local_calibration.sh qlocalb repeat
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
from _rars_local_calibration import MODES, categorical
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from _rars_value_fit import Measurements, Readout, estimate, importance
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment
from study_rars_value import phase


# ---- Reproduce the same receiver-specific training calibrations at their own inputs
def corrections(
    y: Tensor, u: Tensor, order: Tensor, design: list[Measurements], old: Readout,
) -> tuple[dict[str, Readout], dict]:
    """Fit local residuals without seeing any labels of the receiving support half."""
    k, c = len(y), old.logits.size(1)
    active, omitted, _ = [regularize(m, "base_root") for m in design]
    result = {name: Readout(torch.empty_like(old.logits), torch.empty_like(old.parts)) for name in MODES[1:]}
    result["old"] = old
    notes = {}
    first, second = order.tensor_split(2)
    for j, (fit, recv) in enumerate(((first, second), (second, first), (order, slice(k, None)))):
        bills, records = {}, {}
        with phase(bills, "base"):
            target = y[fit]
            pop = torch.bincount(u, minlength=c)+torch.bincount(target, minlength=c)*(k/len(fit))
            weight = torch.cat((.5*importance(target, pop), .5*importance(u, pop)))
            training = [torch.cat((a[fit], b)) for a, b in zip(active, omitted, strict=True)]
            labels = torch.cat((target, u))
            ref = Readout(*estimate(training, labels, pop, training, 4., weight))
            dest = Readout(old.logits[recv], old.parts[recv])
        for mode in MODES[1:]:
            with phase(bills, mode):
                value, record = categorical(ref, labels, weight, dest, mode)
            result[mode].logits[recv] = value.logits
            result[mode].parts[recv] = value.parts
            records[mode] = record
        notes[j] = dict(bills=bills, records=records)
    return result, notes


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
    old = recipe.calibrate(y, u, order, design)
    candidates, notes = corrections(y, u, order, design, old)
    meta = data["meta"]
    shifts = [prior(v.y, ids, v.c) for v in vs]
    off = [v.forward()+bias for v, bias in zip(vs, shifts, strict=True)]
    out, k = {}, len(ids)
    out[source+"/only/off"] = sum(s[:, v.mapping] for v, s in zip(vs, off, strict=True))
    for mode in MODES:
        scores = candidates[mode]
        field = recipe.categorical(labels, y, scores, order)
        terms = []
        for v, bias in zip(vs, shifts, strict=True):
            d = recipe.update(v.h[0], field)
            terms.append(v.forward(d[None])+bias)
        if mode == "old":
            branch = terms
        out[f"{source}/only/{mode}"] = sum(s[:, v.mapping] for v, s in zip(vs, terms, strict=True))
        out[f"{source}/shallow/{mode}"] = scores.logits[k:]
        for label, deep, target in (("late", off, scores), ("60", terms, scores),
                                    ("fixed_output", terms, old), ("fixed_write", branch, scores)):
            out[f"{source}/{label}/{mode}"] = soft(vs, deep, target.logits[k:], recipe.CLASS_WEIGHT)
    torch.save(dict(notes=notes, views=len(vs), key=meta["key"], ids=ids.cpu(), seed=meta["seed"],
                    trial=meta["trial"]), lab.RUNS / args.name / f"{idx}.pt")
    return out


if __name__ == "__main__":
    probe.STUDIES.update(local_calibration="study_rars_local_calibration")
    lab.main()
