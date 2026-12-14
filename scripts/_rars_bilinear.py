"""Training-free affinity injection via the symmetric part of the native QK map.

    bash scripts/run_rars_lab.sh eig1 8 affinity --source GNCELB --args cut1.CEA --panel half1 --evidence hbank1

The bilinear form describes the new-new term with LayerNorm scales held fixed,
before SSMax and without the native-to-new cross terms. It is a hypothesis for
constructing a dictionary, not an identity for the final attention probabilities.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_balance import signal
from _rars_counter2 import render
from _rars_lab import View
from _rars_probe import inputs
from _rars_quota import prior


# ---- Frozen eigenspaces
@lru_cache(maxsize=4)
def axes(block) -> dict:
    """The label space is data-free. Once per checkpoint per worker."""
    q, k, _ = block.attn.in_proj_weight.double().chunk(3)
    scale = block.norm1.weight.double()
    def center(w: Tensor) -> Tensor:
        u = w*scale
        return u-u.mean(1, keepdim=True)
    t = center(q).T @ center(k)
    g = (t+t.T)*.5
    eigenvalue, basis = torch.linalg.eigh(g)
    sign = basis.gather(0, basis.abs().argmax(0)[None]).sign()
    basis = (basis*sign).T.float()
    rng = torch.Generator(device=basis.device).manual_seed(422)
    random = torch.linalg.qr(torch.randn(basis.shape, device=basis.device, generator=rng))[0]
    return dict(positive=basis.flip(0), negative=basis, null=basis[eigenvalue.abs().argsort()], random=random)


def chart(v: View, y: Tensor, n: int, layer: int = 0) -> dict:
    """All control directions have matched centered dictionary energy per label."""
    books = axes(v.pred.tf_icl.blocks[layer])
    base = render(v, v.mapping[y], "center")
    base = base - base.mean(0)
    gain = base.norm() / (v.c-1)**.5
    result = {}
    for name, group in books.items():
        q = group[:n]
        result[name] = (q - q.mean(0))*gain
        if n == v.c:
            r = group[:64]
            proj = (base @ r.T) @ r
            result[name+"_align"] = proj * (base.norm()/proj.norm().clamp_min(.001))
    if n == v.c:
        result["native"] = base
    return result


# ---- Matched responses
def intervention(v: View, y: Tensor, left: Tensor, right: Tensor, shift: Tensor, mode: str) -> dict:
    """Use full class coordinates even on a native digit if requested."""
    counts = F.one_hot(y, left.size(1)).float().mean(0)
    p, q = [(field - shift).softmax(1) for field in (left, right)]
    same = (p + q)*.5 - counts
    center = v.project(same)
    diff = v.project(q - p)
    books = chart(v, y, v.c)
    native = center @ books["native"]
    out = {"native": v.forward(.5*native[None])}
    if mode == "joint_affinity":
        books = chart(v, y, p.size(1))
        center, diff = same, q - p
    for key, book in books.items():
        if key == "native":
            continue
        agreement = center @ book
        out[key] = v.forward(.5 * agreement[None])
        out[key + "_add"] = v.forward((.5*native + .25*agreement)[None])
        out[key + "_polar"] = v.forward(.5*(native + diff @ book)[None])
        if key.endswith("_align"):
            continue
        out[key + "_small"] = v.forward(.25*agreement[None])
        out[key + "_large"] = v.forward(agreement[None])
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Check that the same context receives the same underlying label evidence."""
    if args.mode == "joint_affinity" and len(vs) == 1:
        return {}
    bank = inputs(args, idx, data)
    left, right = [signal(source, args, idx, data, bank, vs[0]) for source in (args.source[0], args.args[0])]
    ids, labels = data["ids"], data["labels"]
    y = labels[ids]
    k = len(ids)
    shift = prior(labels, ids, left.shape[1])
    scores, adjustment = Counter(), 0.
    for v in vs:
        adjustment = adjustment + prior(v.y, ids, v.c)[v.mapping]
        for key, pred in intervention(v, y, left, right, shift, args.mode).items():
            scores[key] += pred[:, v.mapping]
    blend = (left[k:] + right[k:]) * .5
    out = {}
    for key, deep in {"off": raw, **scores}.items():
        z = deep+adjustment
        out["only/" + key] = z
        out["half/" + key] = z.lerp(blend, .5)
        out["two/" + key] = z.lerp(blend, 2./3.)
    return out
