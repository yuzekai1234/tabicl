"""Correct the native attention smoother by a matched control variate.

    bash scripts/run_rars_lab.sh control1 4 control --panel bins1 --evidence bbank1 \
        --source GNCELBR --args branch1.last+E

Let T be a matrix of training-only signals on A and Q, B a layer-specific
value dictionary. Send V - T_A B through the unchanged attention and add T B.
The resulting change is (T - Attention @ T_A) B with no extra attention call.
The signals, scales and dictionaries are computed without pooling queries.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_channels import project
from _rars_joint_fit import group, solve
from _rars_lab import View
from _rars_law import evidence, separate
from _rars_map import center
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import rescale
from tabicl._model import attention


# ---- Dynamic value dictionary without exposing an N by N attention matrix
def regression(t: Tensor, k: int, ridge: float = .1) -> tuple[Tensor, Tensor]:
    """Precompute the ridge map on A for the same conditional field at every layer."""
    src = t[:k]
    centered = t-src.mean(0)
    design = centered[:k]
    gram = design.T @ design
    gram.diagonal().add_(ridge*gram.diagonal().mean().clamp_min(.0001))
    weight = torch.linalg.solve(gram, design.T)
    return centered, weight


def forms(v: View, target: Tensor, p: Tensor, parts: Tensor, order: Tensor) -> dict:
    """Use actual class centroids, probability regression, or all fitted contributions."""
    y = v.mapping[target]
    hot = F.one_hot(y, v.c).float()
    read = (hot/hot.sum(0).clamp_min(1)).T
    prob = v.project(p)
    base = prob-hot.mean(0)
    ratio = center(prob.clamp_min(.0001).log()-hot.mean(0).clamp_min(.0001).log())
    log = rescale(ratio, base, order)
    m = project(v, parts, p)
    detail = m-m.mean(-1, keepdim=True)
    return dict(prob=(base, read), log=(log, read), predicted=regression(base, v.k),
                pieces=regression(m.flatten(1), v.k), detail=regression(detail.flatten(1), v.k))


@contextmanager
def correction(
    v: View, field: tuple, levels: tuple[int, ...], gain: float, rule: str = "difference",
) -> Iterator[None]:
    """Within an independent research worker only. Restore the kernel on failure."""
    t, read = field
    op = attention.bounded_sdpa
    calls = []
    def control(q: Tensor, k: Tensor, value: Tensor, mask: Tensor | None, dropout: float) -> Tensor:
        level = len(calls)
        calls.append(level)
        if level not in levels:
            return op(q, k, value, mask, dropout)
        if mask is not None or dropout or q.size(0)!=1 or len(t)!=q.size(-2) or v.k!=k.size(-2):
            raise ValueError("Expected a single, unmixed native context")
        with torch.autocast("cuda", enabled=False):
            source = value[0].float().transpose(0, 1).flatten(1)
            dictionary = read @ (source-source.mean(0))
            matrix = gain*(t @ dictionary)
            delta = matrix.reshape(len(t), value.size(1), -1).transpose(0, 1)[None]
            stored = delta[:, :, :v.k]
            updated = value if rule == "add" else (value.float()-stored).to(value.dtype)
            native = op(q, k, updated, mask, dropout)
            if rule == "remove":
                return native
            return (native.float()+delta).to(native.dtype)
    with patch.object(attention, "bounded_sdpa", control):
        yield
    if len(calls)!=len(v.pred.tf_icl.blocks):
        raise ValueError("Unexpected number of ICL calls")


def tests(v: View, ids: Tensor, y: Tensor, p: Tensor, parts: Tensor, order: Tensor, mode: str) -> dict:
    """Keep a standard pre-context transfer and a direct mass update for comparison."""
    fields = forms(v, y[ids], p, parts, order)
    mean, factor, *_ = separate(v, y[ids], p, parts, order)
    entry = .25*(mean+factor)[None]
    out = {"entry": v.forward(entry)}
    configurations = []
    if mode == "control":
        for levels in ((0,), (1,), (3,), (6,), (8,), (9,), (10,), (0, 1, 2), (0, 4, 8), (7, 8, 9)):
            for eta in (.25, .75):
                configurations.append(("prob", levels, eta/len(levels), "difference", False))
            configurations.append(("prob", levels, .25/len(levels), "difference", True))
    elif mode == "control_basis":
        for basis in ("prob", "log", "predicted", "pieces", "detail"):
            for levels in ((0,), (0, 3, 6), (8, 9, 10)):
                for add in (True, False):
                    configurations.append((basis, levels, .5/len(levels), "difference", add))
    else:
        raise ValueError(mode)
    for basis, layers, gain, rule, inject in configurations:
        tag = "-".join(map(str, layers))
        key = f"{basis}/{tag}/{gain*len(layers):.2f}/"+("both" if inject else "only")
        with correction(v, fields[basis], layers, gain, rule):
            out[key] = v.forward(entry if inject else None)
    return out


# ---- Same prior correction and direct evidence everywhere
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Measure the conditional benefit over a single strong direct likelihood."""
    bank = inputs(args, idx, data)
    blocks, count, order, y, ids = group(data, args.source[0])
    tree = evidence(args.args[0], args, idx, data, bank, vs[0])
    z, parts = solve(blocks, y[ids], count, order, tree, .5, 4., 0.)
    p = (z-prior(y, ids, z.size(1))).softmax(1)
    pred, adj = Counter(), 0.
    for v in vs:
        adj = adj+prior(v.y, ids, v.c)[v.mapping]
        for name, result in tests(v, ids, y, p, parts, order, args.mode).items():
            pred[name] += result[:, v.mapping]
    return {f"{w}/"+name: (logits+adj).lerp(z[len(ids):], .01*w)
            for name, logits in {"off": raw, **pred}.items() for w in (0, 50, 60)}
