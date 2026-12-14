"""Fit no prediction model. Compare the fixed grid across all internal training splits.

    RARS_LAB=study_rars_column_grid bash scripts/run_rars_lab.sh qgrid1 4 functional \
        --panel bins1 --evidence bbank1 --args population1 shells1 columns --source GC+NV+EBH+R:sqrt

The same input, native support, labels, joint class code and calibrated score
are used in every comparison. The outer laboratory computes metrics last.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor, nn

import _rars_lab as lab
import _rars_probe as probe
import _rars_rei_recipe as recipe
from _rars_append_inputs import features
from _rars_column_mix import INPUTS, METHODS, scores
from _rars_design import CONFIG
from _rars_lab import View
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment
from tabicl._model._tiled_context import tiled_rows


# ---- Repeat the row encoder only if the extra coordinates are actually present
def _extend(model: nn.Module, v: View, raw: Tensor, ids: Tensor, extra: Tensor) -> View:
    grouped = extra.ndim == 3
    x = raw if grouped else torch.cat((raw, extra.to(raw)), 1)
    labels = v.y[ids][None]
    h = tiled_rows(model, x[None], labels, CONFIG, "first", extra_groups=extra[None] if grouped else None)
    with torch.autocast("cuda"):
        active = v.pred.prepare_repr_cache(h[:, :v.k].clone(), labels)
    if h.shape != v.h.shape or active.shape != v.active.shape:
        raise ValueError("Changed the deep sequence")
    return View(v.pred, v.temperature, v.c, v.y, v.mapping, h, active, v.k)


def study(
    args: argparse.Namespace, idx: int, data: dict, model: nn.Module, vs: list[View], raw: Tensor,
) -> dict[str, Tensor]:
    """Generate all interventions on identical evidence, without looking at labels of queries."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    vs = ordered_views(vs, data, model, raw)
    augment(data, idx, args.name, args.args[1], parts)
    if args.source != ["GC+NV+EBH+R:sqrt"] or args.args[2] != "columns":
        raise ValueError("Locked dual-tree evidence required")
    design = list(read(*parts, "GC+NV+EBH+R", "both"))
    score = recipe.calibrate(y, u, order, design)
    signal = recipe.categorical(labels, y, score, order)
    t = score.logits
    p = (t-recipe.prior(labels, y, t.size(1))).softmax(1)
    sources = features(signal, p)
    x = torch.cat((data["x"][ids], data["query"]))
    result = {}
    for name in INPUTS:
        both = {name+"_plain": [], name+"_injected": []}
        for v in vs:
            a = v if name == "native" else _extend(model, v, x, ids, sources[name])
            shift = prior(v.y, ids, v.c)
            d = recipe.update(a.h[0], signal)
            both[name+"_plain"].append(a.forward()+shift)
            both[name+"_injected"].append(a.forward(d[None])+shift)
            del a
        for key, logits in both.items():
            for w, value in scores(vs, logits, t[len(ids):]):
                result[f"{args.source[0]}/{w}/{key}"] = value
    if len(result) != 21*len(METHODS):
        raise ValueError("Incomplete grid")
    return result


if __name__ == "__main__":
    probe.STUDIES.update(functional="study_rars_column_grid")
    lab.main()
