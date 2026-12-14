"""Inspect sparse-reader evidence at original-class resolution on matched training folds.

    bash scripts/run_rars_lab.sh blocks1 8 blocks --source total local tree exact moments global minus_local

A zero-width block is explicitly equivalent to just the fitted class prior.
The basis ablation is an internal scientific control and does not save reader work.
"""

from __future__ import annotations

import argparse
from collections import Counter
from unittest.mock import patch

import torch
from torch import Tensor

from _rars_lab import RUNS, View
from _rars_transfer import steer
from _selective_screen import Screen
from _selective_signal import _strength
from tabicl._model._anchor_posterior import Pullback
from tabicl._model._anchor_fold import FoldGeometry, FoldReadout


# ---- Paired source specification
def _partition(src: Screen, width: int, source: str) -> list[int]:
    t = 10 + src.local.tree.size(2)
    fixed = t + src.fixed.shape[-1]
    names = ["local"]*10 + ["tree"]*(t-10) + ["moments"]*4 + ["exact"]*(fixed-t-4)
    names += ["orbit"]*src.grouping.width + ["product"]*(width - len(names) - src.grouping.width)
    if len(names) != width:
        raise ValueError("Design width does not add up")
    groups = dict(total=set(names), globalonly=set(names)-{"tree", "local"}, structural={"exact", "orbit", "product"},
                  base={"tree", "local"}, geometry={"local", "moments"}, simple={"local", "moments", "exact"})
    if source.startswith("minus_"):
        keep = set(names) - {source[6:]}
    else:
        keep = groups.get(source, {source})
    return [i for i, name in enumerate(names) if name in keep]


def _blocks(data: dict, sources: list[str]) -> dict:
    x, labels, ids, q = (data[key] for key in ("x", "labels", "ids", "query"))
    t = argparse.Namespace(x=x, query=q, y=labels.float(), c=data["meta"]["c"])
    src = Screen.build(t, ids, data["meta"]["seed"], "sparse")
    order = src.order
    k = len(order)
    result = {key: x.new_empty((k + len(q), t.c), dtype=torch.float32) for key in sources}
    left, right = order.tensor_split(2)
    for fit, held in ((left, right), (right, left), (torch.arange(k, device=x.device), order[:0])):
        terms = src.design(held)
        predict = terms[held] if len(held) else src.predict(q)
        dest = held if len(held) else slice(k, None)
        for source in sources:
            if source == "nested":
                continue
            indices = _partition(src, terms.shape[-1], source)
            cal = FoldReadout.fit(terms[fit][:, :, indices], src.local.y[fit], src.u_count, k)
            result[source][dest] = cal.apply(predict[:, :, indices])
    if "nested" in sources:
        score, head = src.cross_fit()
        result["nested"] = torch.cat((score, head.apply(src.predict(q))))
    return result


# ---- Probe use of a single class score tensor
def baseline(vs: list[View], z: Tensor, y: Tensor, raw: Tensor, mode: str = "common") -> dict:
    """Use one shared class signal on both encoded class axes, before the frozen ICL."""
    k, c = vs[0].k, z.shape[1]
    prob = z.softmax(1)
    prior = (torch.bincount(y, minlength=c) + .5) / (k + .5 * c)
    strength = _strength(z[:k]).sqrt()
    log = (z.log_softmax(-1) - prior.log()).clamp(-3, 3)
    out = Counter()
    out["alone"] = z[k:]
    out["late"] = .5 * (raw + z[k:])
    out["arithmetic"] = (.5 * (raw.softmax(-1) + prob[k:])).clamp_min(1.e-9).log()
    for v in vs:
        h = v.h[0].float()
        op = Pullback.fit(h[:k], prob[:k])
        msg = op.message(h, prob)[None] * strength
        out["write"] += v.forward(msg)[:, v.mapping]
        with steer(log, y):
            out["bias"] += v.forward()[:, v.mapping]
        if mode == "detail":
            with steer(log * .75, y):
                out["together"] += v.forward(msg * .5)[:, v.mapping]
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare all data sources with independently matched write and output baselines."""
    if args.mode == "notree":
        original = FoldGeometry.fit

        def no_tree(x: Tensor, y: Tensor, c: int, seed: int, budget: str, steps: int, fused: bool) -> FoldGeometry:
            return original(x, y, c, seed, "none", steps, fused)

        with patch.object(FoldGeometry, "fit", staticmethod(no_tree)):
            archive = _blocks(data, args.source)
    else:
        archive = _blocks(data, args.source)
    torch.save(dict(**archive, key=data["meta"]["key"], assigned=data["meta"]["assigned"]), RUNS / args.name / f"{idx}.pt")
    out = {}
    for source, z in archive.items():
        for name, value in baseline(vs, z, data["labels"][data["ids"]], raw).items():
            out[source + "/" + name] = value
    return out
