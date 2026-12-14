"""Gauge where a native signed class-mean message is useful.

    bash scripts/run_rars_lab.sh layers1 12 layers --source den1.GENCL map1.GDEKTS
    bash scripts/run_rars_lab.sh codes1 12 codes --source den1.GENCL map1.GDEKTS

Examine late layers as diagnostics, not as an extra post-ICL score.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from typing import Iterator

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_basis import deltas, inject
from _rars_lab import View
from _rars_probe import inputs
from _rars_transfer import evidence


# ---- Current-block signal
@contextmanager
def active_value(v: View, z: Tensor, y: Tensor, layers: tuple[int, ...], scale: float) -> Iterator[None]:
    """Project the same signed attention mass at different depths, retaining a single context."""
    p = z.softmax(-1)
    hot = F.one_hot(y, z.shape[1]).float()
    counts = hot.sum(0)
    design = (hot / counts.clamp_min(1)).T
    delta = p - counts / len(y)
    called = []

    def add(m, args, output):
        called.append(m)
        with torch.autocast(output.device.type, enabled=False):
            x = args[2][0].float()
            mu = design @ (x - x.mean(0))
            unit = F.linear(F.linear(mu, m.in_proj_weight.chunk(3)[2].float()), m.out_proj.weight.float())
            return (output.float() + scale * (delta @ unit)[None]).to(output.dtype)

    blocks = v.pred.tf_icl.blocks
    handles = [blocks[i].attn.register_forward_hook(add) for i in layers]
    try:
        yield
        if len(called) != len(layers):
            raise ValueError("Intervention count mismatch")
    finally:
        for h in handles:
            h.remove()


def _layers(v: View, z: Tensor, y: Tensor) -> dict:
    out = {}
    for group in [(i,) for i in (0, 1, 2, 3, 5, 7, 9, 11)] + [(0, 1), (0, 2), (0, 1, 2, 3), tuple(range(12))]:
        for scale in (.5, 1.):
            with active_value(v, z, y, group, scale / len(group)):
                out[f"{'-'.join(str(i) for i in group)}_{scale}"] = v.forward()
    return out


# ---- Effects of posterior entropy, token roles, and original joint labels
def _codes(v: View, z: Tensor, y: Tensor) -> dict:
    out = {}
    for tag, zz, yy in (("all", z, y), ("digit", v.project(z.softmax(-1)).clamp_min(1.e-8).log(), v.mapping[y])):
        if tag == "digit" and z.shape[1] <= 10:
            continue
        for beta in (1., 2., 4.):
            msg = deltas(v, beta * zz, yy)
            for a in (1., 2.):
                with inject(v, msg * a):
                    out[f"{tag}_{beta}_{a}"] = v.forward()
            for rule in ("query", "support", "label"):
                with inject(v, deltas(v, beta * zz, yy, rule)):
                    out[f"{tag}_{beta}_{rule}"] = v.forward()
        if tag == "all" and z.size(1) > 10:
            for beta in (1., 2., 4.):
                marginal = v.project((z * beta).softmax(-1))
                msg = deltas(v, marginal.clamp_min(1.e-8).log(), v.mapping[y])
                with inject(v, msg):
                    out[f"project_{beta}"] = v.forward()
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """For each file-backed evidence source, reuse frozen K states and the same coding."""
    bank = inputs(args, idx, data)
    out = Counter()
    for source in args.source:
        for i, v in enumerate(vs):
            z, y = evidence(source, args, idx, data, bank, i, v)
            arms = _layers(v, z, y) if args.mode == "layers" else _codes(v, z, y)
            for key, pred in arms.items():
                out[source + "/" + key] += pred[:, v.mapping]
    return out
