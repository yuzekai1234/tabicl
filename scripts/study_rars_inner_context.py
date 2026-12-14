"""Estimate the query update and/or the fusion weight from the selected rows on A800.

    bash scripts/run_rars_inner_context.sh qinner first
    bash scripts/run_rars_inner_context.sh qinnerb repeat
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor

import _rars_inner_context as inner
import _rars_lab as lab
import _rars_probe as probe
import _rars_rei_recipe as recipe
from _rars_lab import View
from _rars_latin import soft
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from _rars_value_fit import Measurements
from _rars_value_write import prior as shift
from _selective_flop_context import Context
from _selective_neural_flops import NeuralSpec
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment
from study_rars_value import phase


# ---- One short validation sample strictly inside the existing support set
def estimate(
    model: torch.nn.Module,
    vs: list[View],
    x: Tensor,
    y: Tensor,
    u: Tensor,
    active: Measurements,
    omitted: Measurements,
) -> tuple[dict, dict]:
    """Fit and evaluate a smaller task. No full-table refit, real queries or cached support hidden states."""
    k = len(y)
    fit, hold = inner.partition(k)
    if len(fit) < 4:
        policy = {arm: inner.Setting() for arm in inner.MODES}
        return policy, inner.record(k, fit, hold, policy, {}, [])
    work = {}
    fit_t, hold_t = [torch.as_tensor(v, device=y.device) for v in (fit, hold)]
    m = len(fit)
    c = active[0].size(1)
    with phase(work, "calibration"):
        target = y[fit_t]
        visible = torch.cat((u, target))
        rng = torch.Generator(device=y.device).manual_seed(2083)
        order = torch.randperm(m, generator=rng, device=y.device)
        seq = torch.cat((fit_t, hold_t))
        a = [v[seq] for v in active]
        b = [v[hold_t] for v in active]
        scores = recipe.calibrate(target, u, order, [a, omitted, b])
        importance = shift(visible, target, c).exp().double().cpu().numpy()
        field = recipe.categorical(visible, target, scores, order)
    config = SimpleNamespace(ROW_CONFIG=SimpleNamespace(use_amp=True), ICL_CONFIG=SimpleNamespace(use_amp=True))
    values = {name: [] for name in inner.STATES}
    work.update(prefix=0, suffix=0)
    for j, view in enumerate(vs):
        mapped = view.mapping[target]
        table = SimpleNamespace(x=x[fit_t], y=mapped.to(view.y), query=x[hold_t], config=config,
                                model=model, spec=NeuralSpec.read(model), c=view.c,
                                clf=SimpleNamespace(softmax_temperature=view.temperature))
        ctx = Context(table, torch.arange(m, device=y.device))
        bias = shift(view.mapping[visible], mapped, view.c)
        base = ctx.evaluate()
        values["off"].append(base.logits+bias)
        work["prefix"] += sum(v for s, v in base.cost.items() if s.startswith(("row_", "col_")))
        work["suffix"] += sum(v for s, v in base.cost.items() if not s.startswith(("row_", "col_")))
        with phase(work, f"write{j}"):
            d = recipe.update(ctx.hidden[0], field)
        for name, amount in zip(inner.STATES[1:], inner.DOSE, strict=True):
            result = ctx.evaluate(inner.query_dose(d, m, amount)[None])
            if result.cost != base.cost or result.key != base.key:
                raise ValueError("Pilot context drift")
            values[name].append(result.logits+bias)
        del ctx
    with phase(work, "decode"):
        frozen = torch.stack([torch.stack([
            soft(vs, heads, scores.logits[m:], inner.odds(recipe.CLASS_WEIGHT, s)).double().log_softmax(1)
            for s in inner.SHIFT]) for heads in values.values()]).cpu().numpy()
    # Held-out labels do not enter the calibration or prediction builders above.
    losses = inner.classify_losses(frozen, y[hold_t].cpu().numpy(), importance)
    policy = inner.policies(*losses, k)
    return policy, inner.record(k, fit, hold, policy, work, losses)


# ---- Full ordered support, original readout and exact common decoding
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
    k = len(ids)
    plans, receipt = estimate(model, vs, data["x"][ids], y, u, design[0], design[1])
    field = recipe.categorical(labels, y, old, order)
    terms = {key: [] for key in ("off", *inner.MODES)}
    for view in vs:
        bias = prior(view.y, ids, view.c)
        terms["off"].append(view.forward()+bias)
        delta = recipe.update(view.h[0], field)
        for name in inner.MODES:
            dose = plans[name].dose
            if name != "old" and dose == 1.:
                terms[name].append(terms["old"][-1])
            else:
                terms[name].append(view.forward(inner.query_dose(delta, k, dose)[None])+bias)
    out = {}
    for name, heads in terms.items():
        out[f"{source}/only/{name}"] = sum(z[:, v.mapping] for z, v in zip(heads, vs, strict=True))
    z = old.logits[k:]
    for name in inner.MODES:
        weight = inner.odds(recipe.CLASS_WEIGHT, plans[name].shift)
        for label, branch, w in (("late", "off", weight), ("60", name, weight),
                                 ("fixed_output", name, recipe.CLASS_WEIGHT), ("fixed_write", "old", weight)):
            out[f"{source}/{label}/{name}"] = soft(vs, terms[branch], z, w)
    meta = data["meta"]
    original = sum(item["neural"] for item in data["views"])
    full = sum(item["reference"] for item in data["views"])
    torch.save(dict(receipt=receipt, key=meta["key"], ids=ids.cpu(), seed=meta["seed"], trial=meta["trial"],
                    views=len(vs), original=original, full=full), lab.RUNS / args.name / f"{idx}.pt")
    return out


if __name__ == "__main__":
    probe.STUDIES.update(inner_context="study_rars_inner_context")
    lab.main()
