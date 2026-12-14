"""Transport omitted-label mass into a frozen attention operation.

    bash scripts/run_rars_lab.sh project1 12 project --source blocks2.total joint
    bash scripts/run_rars_lab.sh value1 12 value --source blocks2.total joint

The intervention uses ordinary real-valued messages or class mass constraints.
All attention hooks are temporary, single-process, and confined to the chosen block.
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
from tabicl._model import attention


# ---- Read the native distribution over original keys
@contextmanager
def replace_attention(intervention, layer: int) -> Iterator[None]:
    """Apply a diagnostic to one layer and restore the exact original attention."""
    original = attention.bounded_sdpa
    calls = []

    def redirect(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None, drop: float) -> Tensor:
        calls.append(q.shape[-2])
        if len(calls) - 1 != layer:
            return original(q, k, v, mask, drop)
        if mask is not None or drop or q.shape[0] != 1:
            raise ValueError("Unexpected attention block")
        with torch.autocast(q.device.type, enabled=False):
            return intervention(original, q, k, v)

    attention.bounded_sdpa = redirect
    try:
        yield
        if len(calls) != 12:
            raise ValueError("The true ICL sequence is required")
    finally:
        attention.bounded_sdpa = original


def class_mass(op, q: Tensor, k: Tensor, y: Tensor, c: int) -> Tensor:
    """Use the attention weights themselves, without decoding with a classifier."""
    v = F.one_hot(y, c).to(q.dtype)
    v = F.pad(v, (0, -c % 8)).expand(1, q.size(1), -1, -1).contiguous()
    return op(q, k, v, None, 0.)[..., :c].float()


def mass_projection(z: Tensor, y: Tensor, mode: str, alpha: float):
    """KL projection toward the supplied original-class mass, either pooled or per head."""
    n, c = z.shape
    pi = (torch.bincount(y, minlength=c).float() + .5) / (len(y) + .5 * c)
    p = z.float().softmax(1)

    def intervention(op, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        chunk = max(8, (2**22 // k.shape[-2]) // 8 * 8)
        result = []
        for block, target in zip(q.split(chunk, -2), p.split(chunk)):
            mass = class_mass(op, block, k, y, c)
            if mode == "pool":
                mass = mass.mean(1, keepdim=True)
            if mode == "regular":
                mass = .5 * (mass + pi)
            if mode == "linear":
                shift = ((1. - alpha) * mass + alpha * target).clamp_min(1.e-7).log() - mass.clamp_min(1.e-7).log()
            else:
                shift = alpha * (target.clamp_min(1.e-7).log() - mass.clamp_min(1.e-7).log())
            bias = shift.clamp(-12., 12.).to(q.dtype).index_select(-1, y)
            result.append(op(block, k, v, bias, 0.))
        return torch.cat(result, dim=-2)

    return intervention


def value_shift(z: Tensor, y: Tensor, mode: str, alpha: float):
    """Change only the class-mean component. Preserve within-class native value differences."""
    n, c = z.shape
    p = z.float().softmax(1)
    one = F.one_hot(y, c).float()
    mass = one.sum(0)
    prior = mass / len(y)

    def intervention(op, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        output = op(q, k, v, None, 0.)
        mean = v.float().mean(-2, keepdim=True)
        codes = (one / mass.clamp_min(1)).T @ (v.float() - mean)
        delta = (p - prior) @ codes
        if mode == "replace":
            gram = codes @ codes.transpose(-1, -2)
            diag = gram.diagonal(dim1=-2, dim2=-1)
            diag.add_(.1 * diag.mean(-1, keepdim=True) + 1.e-6)
            inv = torch.linalg.solve(gram, codes)
            delta -= ((output.float() - mean) @ codes.transpose(-1, -2)) @ inv
        elif mode in ("class", "query"):
            block = max(64, (2**24 // k.shape[-2]) // 8 * 8)
            attention_mass = torch.cat([class_mass(op, piece, k, y, c) for piece in q.split(block, -2)], -2)
            delta = (p - attention_mass) @ codes
        if mode == "query":
            delta[..., :len(y), :] = 0.
        return (output.float() + alpha * delta).to(output.dtype)

    return intervention


# ---- Contrast location and constraint
def deliver(view: View, z: Tensor, y: Tensor, mode: str) -> dict:
    """Apply one intervention per deep forward, no output fusion."""
    if mode == "project":
        schedule = [(0, m, w) for m in ("ratio", "pool", "linear", "regular") for w in (.25, .5, .75, 1.)]
        op = mass_projection
    elif mode == "value":
        schedule = [(0, m, w) for m in ("add", "replace", "class", "query") for w in (.25, .5, .75, 1.)]
        op = value_shift
    elif mode == "location":
        schedule = [(layer, m, .5) for layer in (0, 1, 3, 6, 9) for m in ("ratio", "pool")]
        op = mass_projection
    else:
        raise ValueError(mode)
    out = {}
    for layer, rule, w in schedule:
        with replace_attention(op(z, y, rule, w), layer):
            out[f"{rule}_{w}_l{layer}"] = view.forward()
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """A sample ceiling for memory-expensive early-stage diagnostics is explicit."""
    if "small" in args.args and vs[0].k > 3800:
        return {}
    bank = inputs(args, idx, data)
    out = Counter()
    for source in args.source:
        for i, v in enumerate(vs):
            z, y = evidence(source, args, idx, data, bank, i, v)
            for key, pred in deliver(v, z, y, args.mode).items():
                out[source + "/" + key] += pred[:, v.mapping]
        out["control"] = raw
    return out
