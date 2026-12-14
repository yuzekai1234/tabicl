"""Training-only study of a shared auxiliary metric in frozen attention.

    RARS_LAB=study_rars_coupling bash scripts/run_rars_lab.sh coupling1 4 coupling \
        --panel bins1 --args population1 shells1 --source GNCERB:both:dual

Represent the affinity of two likelihood fields by a squared Euclidean
distance. Concatenate short keys and queries rather than creating a dense
mask. Include the same-width zero controls because this can change kernels.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

import _rars_lab as lab
import _rars_probe as probe
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import separate
from _rars_population import context
from _rars_quota import prior
from study_rars_omission import augment, fit
from tabicl._model import attention


# ---- A low-rank distance term after native query scaling. Values are never augmented with evidence.
def _shrink(t: Tensor, d: int = 15) -> Tensor:
    if t.size(1) <= d:
        return t
    gen = torch.Generator(device=t.device).manual_seed(353)
    mat = torch.randn((t.size(1), d), generator=gen, device=t.device)
    return t @ (mat / d**.5)


def _native(u: Tensor) -> Tensor:
    z = u - u.mean(1, keepdim=True)
    z = _shrink(z) / u.size(1)**.5
    return z / (1 + z.square().sum(1, keepdim=True)).sqrt()


def fields(p: Tensor, m: Tensor) -> dict:
    """Only on or off gets the full unmodified, identically fitted likelihood in the late vote."""
    u = (m - m.mean(1, keepdim=True))
    v = (u - u.mean(2, keepdim=True)).flatten(1)
    c = _native(p.clamp_min(1.e-5).log())
    r = _native(v)
    return {"zero": torch.zeros_like(c), "hellinger": _shrink(p.sqrt()), "log": c, "contrast": r,
            "combined": _shrink(torch.cat((c, r), 1)) / 2**.5}


@contextmanager
def distance(u: Tensor, k: int, layers: range, scale: float) -> Iterator[None]:
    """Realize -scale/2 ||u_i-u_j||^2 up to an irrelevant query-specific constant."""
    count = 0
    original = attention.bounded_sdpa
    if u.size(1) > 15:
        raise ValueError("Unexpected width")
    # Two extra dot products per source-receiver dimension if the extra value channels are materialized.
    a = F.pad(torch.cat((u, torch.ones_like(u[:, :1])), 1), (0, 15-u.size(1)))
    key = u[:k]
    b = F.pad(torch.cat((key, -.5 * key.square().sum(1, keepdim=True)), 1), (0, 15-u.size(1)))

    def add(q: Tensor, s: Tensor, v: Tensor, mask: Tensor | None, dropout: float) -> Tensor:
        nonlocal count
        layer = count
        count += 1
        if layer not in layers:
            return original(q, s, v, mask, dropout)
        if mask is not None or dropout or len(u) != q.size(-2) or k != s.size(-2) or q.size(0) != 1:
            raise ValueError("Expected an intact ICL block")
        d = q.size(-1)
        extra_q = (a * (scale * d**.5)).to(q.dtype).expand(1, q.size(1), -1, -1)
        extra_k = b.to(s.dtype).expand(1, s.size(1), -1, -1)
        z = F.scaled_dot_product_attention(torch.cat((q, extra_q), -1), torch.cat((s, extra_k), -1),
                                           F.pad(v, (0, 16)), scale=d**-.5)
        return z[..., :d].contiguous()

    with patch.object(attention, "bounded_sdpa", add):
        yield
    if count != 12:
        raise RuntimeError(("Kernel switch or unexpected ICL depth", count))


def intervention(v: View, change: Tensor, signals: dict) -> dict[str, Tensor]:
    """Use both the paired direct control and the paired entry write with no output changes."""
    result = {"off": v.forward(), "on": v.forward(change)}
    for name, layers in (("all", range(12)), ("early", range(4)), ("mid", range(4, 10)), ("end", range(8, 12))):
        for kind, u in signals.items():
            for weight in ((.25, 1.) if kind != "zero" else (0.,)):
                if name != "all" and weight == .25:
                    continue
                with distance(u, v.k, layers, weight):
                    result[f"{name}_{kind}_{weight}"] = v.forward()
                with distance(u, v.k, layers, weight):
                    result[f"{name}_{kind}_{weight}_on"] = v.forward(change)
    return result


# ---- All label access and measurement are confined to the internal training problem
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Keep priors, source, real support, code and readout unchanged for every intervention."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    if any("V" in src or "H" in src for src in args.source):
        augment(data, idx, args.name, args.args[1], parts)
    out = {}
    for source in args.source:
        z, m = fit(parts, source, y, u, order)
        p = (z - prior(labels, ids, z.size(1))).softmax(1)
        logits = {}
        signals = fields(p, m)
        for v in vs:
            common, contrast, *_ = separate(v, labels[ids], p, m, order)
            offset = prior(v.y, ids, v.c)
            for name, value in intervention(v, .25 * (common + contrast)[None], signals).items():
                logits.setdefault(name, []).append(value + offset)
        for name, value in logits.items():
            out[f"{source}/only/{name}"] = sum(scores[:, v.mapping] for v, scores in zip(vs, value))
            out[f"{source}/60/{name}"] = soft(vs, value, z[len(ids):], .60)
    return out


if __name__ == "__main__":
    probe.STUDIES.update(coupling="study_rars_coupling")
    lab.main()
