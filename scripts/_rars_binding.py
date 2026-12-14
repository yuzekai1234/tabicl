"""Pair a single omitted-row distribution with input or repeated value transport.

    bash scripts/run_rars_lab.sh bind1 8 bind --source hist1.N hist1.NC hist1.GNCEL
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor

from _rars_counter2 import render, write
from _rars_lab import View
from _rars_labelcode import native_maps
from _rars_link import route
from _rars_maxmarg import code_options, marginal
from _rars_probe import inputs
from _rars_spread import new_view
from _rars_transfer import evidence


# ---- Equal shallow evidence and identical real support
def adapted(model, vs: list[View], data: dict, z: Tensor, grid: str = "wide") -> list[View]:
    """Re-encode only if required by the 10-label capacity of the native head."""
    if len(vs) == 1 or grid == "fixed":
        return vs
    ids, labels = data["ids"], data["labels"]
    sample = torch.cat((data["x"][ids], data["query"]))
    code, width = code_options(z, labels[ids], z.shape[1])[grid]
    maps = native_maps(vs, code, width)
    return [new_view(model, old, sample, m, ids, labels) for old, m in zip(vs, maps)]


def bind(vs: list[View], y: Tensor, z: Tensor) -> dict:
    """One posted probability table. Compare where its values go and how often."""
    out = Counter()
    for v in vs:
        m = v.mapping
        target = m[y]
        p = v.project(z.softmax(1))
        book = render(v, target, "center")
        shift = write(book, p, target) * .75
        out["base"] += v.forward()[:, m]
        out["input"] += v.forward(shift)[:, m]
        if len(vs) > 1:
            prob = marginal(z, m, v.c, float("inf"))
            out["max"] += v.forward(.75 * write(book, prob, target))[:, m]
        for gain in (.5, 1.):
            plan = {l: gain/3 for l in range(8, 11)}
            with route(v, z, y, plan):
                out[f"twin{gain}"] += v.forward(shift)[:, m]
            with route(v, z, y, plan):
                out[f"last{gain}"] += v.forward()[:, m]
    if len(vs) == 1:
        out["max"] = out["input"]
    out["alone"] = z[len(y):]
    for name in ("base", "input"):
        a, b = out[name], out["alone"]
        for i in (2, 4, 5, 6, 8):
            w = i / 10.
            out[f"{name}_log{i}"] = a.lerp(b, w)
            out[f"{name}_prob{i}"] = (a.softmax(1).lerp(b.softmax(1), w)).clamp_min(1.e-12).log()
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Cross a fixed shallow readout and the value-space update."""
    bank = inputs(args, idx, data)
    out = {}
    for source in args.source:
        z, y = evidence(source, args, idx, data, bank, 0, vs[0])
        chosen = adapted(model, vs, data, z, args.args[0] if args.args else "wide")
        for key, pred in bind(chosen, y, z).items():
            out[f"{source}/{key}"] = pred
    return out
