"""Represent the omitted supervision by its discriminative feature subspace.

    bash scripts/run_rars_lab.sh span1 8 moments --source hist1.GNCELB --args mean cov both top random

A and Q share the same fixed U projection; no query row enters the subspace.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_counter2 import render, write
from _rars_design import encode, standardize
from _rars_lab import View
from _rars_map import support
from _rars_probe import inputs
from _rars_transfer import evidence


# ---- Sliced inverse moments in the omitted population
def directions(x: Tensor, y: Tensor, q: Tensor, c: int, seed: int, size: int = 6) -> dict:
    """Direction of mean and covariance variation conditioned on class."""
    n, d = x.shape
    gen = torch.Generator(device=x.device).manual_seed(seed + 71)
    rand = torch.randn(d, size, generator=gen, device=x.device)
    a = x.double()
    center, scale = a.mean(0), a.std(0).clamp_min(1.e-7)
    u, v = [((part.double()-center)/scale).clamp(-6, 6) for part in (x, q)]
    total = u.T @ u / n
    total.diagonal().add_(min(.5, d/n))
    whitener = torch.linalg.inv(torch.linalg.cholesky(total)).T
    z = u @ whitener
    hot = F.one_hot(y, c).double()
    count = hot.sum(0)
    means = (hot.T @ z) / count.clamp_min(1)[:, None]
    linear = (means.T * (count/n)) @ means
    noise = z - means[y]
    shared = noise.T @ noise / n
    change = torch.zeros_like(shared)
    for j in range(c):
        piece = noise[y == j]
        diff = (piece.T @ piece - count[j]*shared) / (count[j] + d)
        change += (count[j]/n) * (diff @ diff.T)
    def axis(gram: Tensor) -> Tensor:
        val, vec = torch.linalg.eigh(gram)
        vectors = vec.flip(1)[:, :size]
        sign = torch.sign(vectors.gather(0, vectors.abs().argmax(0)[None]))
        return (whitener @ (vectors * sign)).float()
    full = linear + change
    h = v.float()
    order = torch.argsort((whitener @ full @ whitener.T).diagonal(), descending=True, stable=True)
    return dict(mean=h @ axis(linear)[:, :max(1, c-1)], cov=h @ axis(change), both=h @ axis(full),
                random=h @ rand, top=h[:, order[:size]])


def alternatives(data: dict) -> dict:
    """Define a small number of label-aware projection features."""
    x, y, q, c, _, _, _, _, _ = support(data)
    return directions(x, y, q, c, data["meta"]["seed"])


def benchmark(predictions: dict, raw: Tensor, z: Tensor, peer: Tensor) -> dict:
    """Use one strong common late arm. The two peers each have access to their own full output."""
    out = {}
    for name, logits in {"off": raw, **predictions}.items():
        out[f"only/{name}"] = logits
        out[f"half/{name}"] = .5 * logits + .25 * (z + peer)
        out[f"two/{name}"] = (logits + z + peer) / 3.
        out[f"field/{name}"] = .5 * (logits + z)
    return out


def intervention(model, data: dict, v: View, columns: dict, z: Tensor, peer: Tensor, y: Tensor) -> dict:
    """Contrast appending groups versus merging with existing row states."""
    ids = data["ids"]
    x = torch.cat((data["x"][ids], data["query"]))
    target = v.mapping[y]
    p = v.project(.5*(z.softmax(1) + peer.softmax(1)))
    book = render(v, target, "center")
    delta = .5 * write(book, p, target)
    out = {"consensus": v.forward(delta)}
    for label, features in columns.items():
        sample = standardize(features, v.k)
        groups = model.col_embedder.feature_grouping(sample[None])
        h = encode(model, x, v.y[ids], groups)
        change = h - v.h.float()
        out[label] = v.forward(change)
        out[label + "_both"] = v.forward(change + delta)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Test replacing the native feature geometry before the same supervised readout."""
    bank = inputs(args, idx, data)
    z, y = evidence(args.source[0], args, idx, data, bank, 0, vs[0])
    peer = bank["joint"]
    variants = alternatives(data)
    columns = {key: variants[key] for key in args.args}
    out = Counter()
    for v in vs:
        for key, post in intervention(model, data, v, columns, z, peer, y).items():
            out[key] += post[:, v.mapping]
    return benchmark(out, raw, z[len(y):], peer[len(y):])
