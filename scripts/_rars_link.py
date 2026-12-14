"""Bind one precomputed class contrast to native values over a frozen depth sequence.

    bash scripts/run_rars_lab.sh depth1 12 depth --source fold1.penalty_1.0 den1.GENCL
    bash scripts/run_rars_lab.sh pair1 12 pairs --source fold1.penalty_1.0 den1.GENCL
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from typing import Iterator

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_lab import View
from _rars_probe import inputs
from _rars_transfer import evidence


# ---- Dynamic dictionaries in the same label coordinates
@contextmanager
def route(v: View, z: Tensor, y: Tensor, plan: dict[int, float], mode: str = "all") -> Iterator[None]:
    """Determine class offsets before layer 0, without targeting any output coordinates."""
    hot = F.one_hot(y, z.size(1)).float()
    cnt = hot.sum(0)
    left = z.softmax(1) - cnt / len(y)
    right = (hot / cnt.clamp_min(1)).T
    blocks = v.pred.tf_icl.blocks
    levels = {blocks[l].attn: l for l in plan}
    called = []

    def add(module, args, output):
        level = levels[module]
        called.append(level)
        with torch.autocast("cuda", enabled=False):
            bank = args[2][0].float()
            if level == 0 and mode in ("pure", "both"):
                bank = bank - blocks[0].norm1(v.h[:, :v.k].float())[0]
            mu = right @ (bank - bank.mean(0))
            first = F.linear(mu, module.in_proj_weight.chunk(3)[2].float())
            codes = F.linear(first, module.out_proj.weight.float())
            correction = left @ codes
            if level > 0 and mode in ("query", "both"):
                correction[:v.k] = 0.
            return (output.float() + plan[level] * correction[None]).to(output.dtype)

    handles = [m.register_forward_hook(add) for m in levels]
    try:
        yield
        if sorted(called) != sorted(plan):
            raise ValueError("Unexpected repeated update")
    finally:
        for handle in handles:
            handle.remove()


def intervention(v: View, z: Tensor, y: Tensor, style: str) -> dict:
    """Isolate the effect of the layer at equal amplitude and with an increasing total amplitude."""
    plans = {}
    if style == "depth":
        for l in (1, 4, 6, 7, 8, 9, 10, 11):
            for a in (1., 2.):
                plans[f"l{l}_{a}"] = {l: a}
        for first, last in ((0, 3), (0, 11), (6, 11), (8, 10)):
            for weight in (1., 2., 4.):
                plans[f"range{first}-{last}_{weight}"] = {l: weight/(last-first+1) for l in range(first, last+1)}
    if style == "pairs":
        for l in (1, 3, 6, 8, 9, 10):
            for a, b in ((1., .5), (1., 1.), (.5, .5)):
                plans[f"l0-{l}_{a}-{b}"] = {0: a, l: b}
    out = {}
    for label, plan in plans.items():
        with route(v, z, y, plan):
            out[label] = v.forward()
    if style == "roles_depth":
        for start in (0., .5, 1.):
            for mode in ("all", "pure", "query", "both"):
                for j in (8, 9, 10):
                    with route(v, z, y, {0: start, j: 1.}, mode):
                        out[f"{mode}_{start}_{j}"] = v.forward()
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Share only the frozen model and immutable feature scores across arms."""
    bank = inputs(args, idx, data)
    out = Counter()
    for source in args.source:
        for i, v in enumerate(vs):
            z, y = evidence(source, args, idx, data, bank, i, v)
            for key, pred in intervention(v, z, y, args.mode).items():
                out[source + "/" + key] += pred[:, v.mapping]
    return out
