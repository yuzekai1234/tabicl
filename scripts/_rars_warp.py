"""Use U labels to bend the geometry of each existing feature, keeping the column count fixed.

    bash scripts/run_rars_lab.sh warp1 8 warp --panel half1 --evidence hbank1 --source GNCELB --args cut1.CEA

Each feature's independent rank blocks are evaluated from U only, never from a query outcome.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor

from _rars_accum import _gain, _unique
from _rars_balance import signal
from _rars_counter2 import render, write
from _rars_design import encode
from _rars_lab import View
from _rars_map import support
from _rars_probe import inputs
from _rars_quota import prior


# ---- Best univariate empirical likelihood
def _conditional(a: Tensor, y: Tensor, b: Tensor, c: int) -> tuple:
    n = len(a)
    prior = (torch.bincount(y, minlength=c)+1.)/(len(y)+c)
    ref = a.T.contiguous().sort(1).values
    src = torch.searchsorted(ref, a.T.contiguous())
    dst = torch.searchsorted(ref, b.T.contiguous())
    missing = ref.gather(1, dst.clamp_max(n-1)) != b.T
    best, x, q = None, None, None
    for bins in (0, 4, 16, 64):
        if bins:
            ca = src*bins//n
            cb = (dst*bins//n).clamp_max(bins-1)
        else:
            ca, cb = src, dst.masked_fill(missing, n)
        tx, tq = _unique(ca, cb)
        g = _gain(tx, y, c)
        if best is None:
            best, x, q = g, tx, tq
        else:
            x, q = torch.where((g > best)[:, None], tx, x), torch.where((g > best)[:, None], tq, q)
            best = torch.maximum(best, g)
    hist = a.new_zeros((len(x), (n+1)*c)).scatter_add_(1, x*c+y, torch.ones_like(x, dtype=a.dtype))
    hist = hist.view(len(x), n+1, c)
    count = hist.sum(-1)
    ratio = (hist + 8.*prior) / (count[..., None]+8.) - prior
    # A class direction for each feature, selected using U labels and U mass only.
    gram = ratio.transpose(1, 2) @ (count[..., None]*ratio)
    direction = torch.linalg.eigh(gram.double()).eigenvectors[..., -1].float()
    value = (ratio @ direction[..., None])[..., 0]
    source = value.gather(1, x)
    sign = ((source-source.mean(1, keepdim=True))*a.T).sum(1).sign()
    scale = source.std(1, keepdim=True).clamp_min(.0001)
    z = ((value.gather(1, q)-source.mean(1, keepdim=True))/scale).clamp(-5, 5)
    count = (ref[:, 1:] != ref[:, :-1]).sum(1) + 1
    return (z*sign[:, None]).T, best, count


def warp(data: dict) -> dict:
    """Apply a signed conditional projection at matched feature scale."""
    x, labels, q, c, _, _, _, _, _ = support(data)
    width = max(1, 2**21//(len(x)*c))
    chunks = [_conditional(a, labels, b, c) for a, b in zip(x.split(width, 1), q.split(width, 1))]
    coord = torch.cat([t[0] for t in chunks], 1)
    gain = torch.cat([t[1] for t in chunks])
    unique = torch.cat([t[2] for t in chunks])
    signal = gain > 0
    axes = torch.argsort(gain, descending=True, stable=True)[:min(4, q.size(1))]
    mix = {}
    for tag, mask in (("all", signal), ("nominal", signal & (unique>2) & (unique<=32))):
        corrected = torch.where(mask[None], coord, q)
        for t in (.25, .5, 1.):
            mix[f"{tag}_{t}"] = q.lerp(corrected, t)
    mix["extra"] = torch.cat((q, coord[:, axes]), 1)
    return mix


def estimate(v: View, model, y: Tensor, left: Tensor, right: Tensor, shift: Tensor, fields: dict) -> dict:
    """Re-encode the same K and every query after the geometric change."""
    p = .5*((left-shift).softmax(1) + (right-shift).softmax(1))
    target = v.mapping[y]
    labels = target.to(v.y.dtype)
    book = render(v, target, "center")
    delta = .5*write(book, v.project(p), target)
    out = {"value": v.forward(delta)}
    for key, feature in fields.items():
        corrected = encode(model, feature, labels) - v.h.float()
        out[key] = v.forward(corrected)
        out[key + "_both"] = v.forward(corrected + delta)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Separate geometry, value and combined updates against the same strong output."""
    bank = inputs(args, idx, data)
    z, t = [signal(src, args, idx, data, bank, vs[0]) for src in (args.source[0], args.args[0])]
    ids, labels = data["ids"], data["labels"]
    y, k = labels[ids], len(ids)
    shift = prior(labels, ids, z.size(1))
    out = Counter()
    change = warp(data)
    adjustment = 0.
    for v in vs:
        adjustment = adjustment + prior(v.y, ids, v.c)[v.mapping]
        for key, pred in estimate(v, model, y, z, t, shift, change).items():
            out[key] += pred[:, v.mapping]
    direct = .5*(z[k:] + t[k:])
    ans = {}
    for key, deep in {"off": raw, **out}.items():
        ans[f"only/{key}"] = deep + adjustment
        ans[f"half/{key}"] = (deep + adjustment).lerp(direct, .5)
        ans[f"two/{key}"] = (deep + adjustment).lerp(direct, 2./3.)
    return ans
