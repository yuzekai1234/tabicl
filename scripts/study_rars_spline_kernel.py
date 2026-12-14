"""Per-view evidence switches for the rank spline kernel study on A800.

    bash scripts/run_rars_spline_kernel.sh qsplk first
    bash scripts/run_rars_spline_kernel.sh qsplkb repeat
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
from _rars_spline_kernel import MODES, extend, extract
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from _rars_value_fit import Measurements, Readout
from study_rars_block_reads import _partition
from study_rars_compact import bank_inputs
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment
from study_rars_value import phase


# ---- Recover the original five disjoint reference fits
def corrections(
    data: dict, y: Tensor, u: Tensor, order: Tensor, design: list[Measurements],
) -> tuple[dict[str, Readout], dict]:
    """Use the same features, support order, vocabulary and held-out groups."""
    meta = data["meta"]
    seed, c = meta["seed"], meta["c"]
    x, labels, q = data["x"].float(), data["labels"], data["query"].float()
    raw, other, dest, folds = bank_inputs(x, labels, q, data["ids"], seed)
    if not torch.equal(u, other) or not torch.equal(y, labels[data["ids"]]):
        raise ValueError("Changed row order")
    if any(m[3].size(2) != 9 for m in design):
        raise ValueError("Expected three stages")
    work = [{} for _ in range(5)]
    a = extract(raw, other, dest, c, seed, work[0])
    b = {name: raw.new_empty(len(u), c, 3) for name in a}
    for j, (keep, hold) in enumerate(_partition(folds, len(u)), 1):
        holdout = extract(raw[keep], u[keep], raw[hold], c, seed, work[j])
        for name in b:
            b[name][hold] = holdout[name]
    n = extract(x, labels, q, c, seed, work[-1])
    scores, calibration = {}, {}
    for mode in MODES:
        with phase(calibration, mode):
            parts = []
            for original, extra in zip(design, [a, b, n], strict=True):
                groups = list(original)
                groups[3] = extend(groups[3], extra, mode, 6, 3)
                parts.append(groups)
            scores[mode] = recipe.calibrate(y, u, order, parts)
    return scores, dict(work=work, calibration=calibration, neural=sum(v["neural"] for v in data["views"]))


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
    candidates, notes = corrections(data, y, u, order, design)
    old = candidates["old"]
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
    probe.STUDIES.update(spline_kernel="study_rars_spline_kernel")
    lab.main()
