"""Pre-computable, low-rank writes in the native attention value coordinates.

    bash scripts/run_rars_lab.sh vo1 12 vo --source blocks2.total joint map1.GDEKTS
    bash scripts/run_rars_lab.sh vo2 12 basis --source blocks2.total joint

The additive signed attention operator never builds an attention matrix.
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


# ---- Pre-ICL computation
def deltas(v: View, z: Tensor, y: Tensor, rule: str = "vo") -> Tensor:
    """Apply a conditional class distribution in the native dictionary of the first value map."""
    k, c = v.k, z.shape[1]
    p = z.softmax(1)
    hot = F.one_hot(y, c).float()
    counts = hot.sum(0)
    pi = counts / k
    shift = p - pi
    block = v.pred.tf_icl.blocks[0]
    if not block.norm_first:
        raise ValueError("Only for frozen pre-normalized attention")
    x = block.norm1(v.active.float())[0]
    if rule == "label":
        x = x - block.norm1(v.h[:, :k].float())[0]
    elif rule == "feature":
        x = block.norm1(v.h[:, :k].float())[0]
    x = x - x.mean(0)
    design = (hot / counts.clamp_min(1)).T
    if rule in ("forecast", "noise", "inverse", "mix"):
        smooth = p[:k] - p[:k].mean(0)
        if rule == "forecast":
            design = (smooth / counts.clamp_min(1)).T
        elif rule == "noise":
            design = ((hot - p[:k]) / counts.clamp_min(1)).T
        else:
            if rule == "mix":
                smooth = .5 * smooth + .5 * (hot - pi)
            gram = smooth.T @ smooth
            gram.diagonal().add_(.1 * counts + .001)
            design = torch.linalg.solve(gram, smooth.T)
    elif rule == "pcenter":
        shift = p - p[:k].mean(0)
    elif rule == "power":
        shift = (z * 1.5).softmax(1) - pi
    elif rule == "flat":
        shift = (z * .66).softmax(1) - pi
    elif rule in ("support", "query"):
        if rule == "query":
            shift[:k] = 0.
        else:
            shift[k:] = 0.
    weight = block.attn.in_proj_weight.chunk(3)[2].float()
    unit = F.linear(F.linear(design @ x, weight), block.attn.out_proj.weight.float())
    return (shift @ unit)[None]


@contextmanager
def inject(v: View, change: Tensor, after: int = 0, end: bool = False) -> Iterator[None]:
    """Keep the native path and add one precomputed message before its first feed-forward block."""
    block = v.pred.tf_icl.blocks[after]
    calls = []

    def add(m, args, output):
        if calls or not torch.is_tensor(output) or output.shape != change.shape:
            raise ValueError("Missing original attention output")
        calls.append(True)
        return (output.float() + change).to(output.dtype)

    hook = (block if end else block.attn).register_forward_hook(add)
    try:
        yield
        if len(calls) != 1:
            raise ValueError("Repeated ICL block")
    finally:
        hook.remove()


def deliver(v: View, z: Tensor, y: Tensor, mode: str) -> dict:
    """Separate row-stream, attention and feed-forward entry points on matched activations."""
    out = {}
    msg = deltas(v, z, y)
    if mode == "vo":
        for a in (.5, .75, 1., 1.5, 2., 3.):
            with inject(v, msg * a):
                out[f"vo_{a}"] = v.forward()
        for a in (.5, 1., 2.):
            out[f"pre_{a}"] = v.forward(a * msg)
            with inject(v, msg * a, end=True):
                out[f"end_{a}"] = v.forward()
    elif mode == "basis":
        for rule in ("vo", "label", "feature", "forecast", "noise", "inverse", "mix", "pcenter",
                     "flat", "power", "support", "query"):
            delta = deltas(v, z, y, rule)
            with inject(v, delta):
                out[rule] = v.forward()
    else:
        raise ValueError(mode)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compute scores without any post-hoc fusion or class prior correction."""
    bank = inputs(args, idx, data)
    out = Counter()
    for source in args.source:
        for i, v in enumerate(vs):
            z, y = evidence(source, args, idx, data, bank, i, v)
            for key, pred in deliver(v, z, y, args.mode).items():
                out[source + "/" + key] += pred[:, v.mapping]
    return out
