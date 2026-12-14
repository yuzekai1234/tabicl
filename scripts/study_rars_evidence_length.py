"""Factor length inputs and the locked categorical update on A800.

    bash scripts/run_rars_evidence_length.sh qlen first
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from types import SimpleNamespace

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
import _rars_rei_recipe as recipe
from _rars_column_depth import encode
from _rars_evidence_length import MODES, plan, report_size, skill
from _rars_lab import View
from _rars_latin import soft
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from _rars_value_write import prior as full_shift
from _selective_neural_flops import ShapeTrace
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment


# ---- Preserve the frozen support vocabulary, sequence, precision and prediction rule
CFG = SimpleNamespace(ROW_CONFIG=SimpleNamespace(use_amp=True), ICL_CONFIG=SimpleNamespace(use_amp=True))


def study(args: argparse.Namespace, idx: int, data: dict, model: torch.nn.Module, vs: list[View], raw: Tensor) -> dict:
    """Vary only the reported size and the pre-ICL update."""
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
    mask = torch.ones_like(labels, dtype=torch.bool)
    mask[ids] = False
    selected_first = torch.cat((ids, torch.where(mask)[0]))
    x = torch.cat((data["x"][selected_first], data["query"]))
    k = len(ids)
    shifts = [prior(v.y, ids, v.c) for v in vs]
    out, costs = {}, []
    p = (scores.logits[:k]-full_shift(labels, y, scores.logits.size(1))).softmax(1)
    explained = skill(torch.nn.functional.one_hot(y.long(), p.size(1)), p)
    sizes = [plan(name, len(labels), k, explained) for name in MODES]
    original = []
    for entry in sizes:
        mode = entry.mode
        key = "old" if mode == "native" else mode
        off, on = [], []
        for j, v in enumerate(vs):
            if mode != "native" and entry.data == "native" and entry.column[0] == k:
                prefix = original[j]
            else:
                with report_size(model, entry, True):
                    prefix = encode(model, CFG, x, v.y[selected_first], k, entry.data, "first")
            if mode == "native":
                original.append(prefix)
            if mode == "native" and (not torch.equal(v.h, prefix.hidden) or not torch.equal(v.active, prefix.active)):
                raise ValueError("Column replay failed")
            new = replace(v, h=prefix.hidden, active=prefix.active)
            d = recipe.update(new.h[0], field)
            with report_size(model, entry, False):
                off.append(new.forward())
                with ShapeTrace(model).capture() as trace:
                    on.append(new.forward(d[None]))
            trace.actual.update(prefix.actual)
            trace.verify(prefix.bill)
            costs.append(dict(arm=key, view=j, **prefix.bill))
            del prefix, new
        no_prior = sum(s[:, v.mapping] for s, v in zip(off, vs, strict=True))
        out[source+"/raw/"+key] = no_prior
        for label, logits, alone in (("late", off, "prior"), ("60", on, "only")):
            terms = [s+b for b, s in zip(shifts, logits, strict=True)]
            out[f"{source}/{alone}/{key}"] = sum(s[:, v.mapping] for s, v in zip(terms, vs, strict=True))
            out[f"{source}/{label}/{key}"] = soft(vs, terms, scores.logits[k:], recipe.CLASS_WEIGHT)
    meta = data["meta"]
    torch.save(dict(costs=costs, settings=[e.counts() for e in sizes], key=meta["key"], ids=ids.cpu(),
                    seed=meta["seed"], trial=meta["trial"]),
               lab.RUNS / args.name / f"{idx}.pt")
    return out


if __name__ == "__main__":
    probe.STUDIES.update(evidence_length="study_rars_evidence_length")
    lab.main()
