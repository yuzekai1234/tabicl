"""Original resolution v2 reference, coding studies and paired late frontiers.

    bash scripts/run_rars_lab.sh frontier1 12 frontier --source den1.GENCL joint map1.GDEKTS
    bash scripts/run_rars_lab.sh codeset1 12 codeset --source den1.GENCL

The coding diagnostic uses only the 12 tasks requiring a class code.
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_basis import deltas, inject
from _rars_design import CONFIG
from _rars_lab import View
from _rars_probe import inputs
from _rars_transfer import evidence
from _selective_calibrated import _Resolved
from tabicl._model._tiled_context import tiled_rows


# ---- No approximations for the previous baseline
def old(vs: list[View], data: dict, bank: dict, raw: Tensor) -> dict:
    """Reconstruct the original two-source model, with the prior and per-digit write."""
    prior, edited, shallow = torch.zeros_like(raw), torch.zeros_like(raw), torch.zeros_like(raw)
    ids = data["ids"]
    for v, view, original in zip(vs, data["views"], bank["sparse"]):
        def count(t: Tensor) -> Tensor:
            return (torch.bincount(t.long(), minlength=v.c) + 1.).log()
        shift = count(v.y) - count(v.y[ids])
        shift = shift - shift.mean()
        s = original["s"]
        delta = _Resolved(s, v.k, .5, None, original["order"])(v.h)
        updated = v.forward(delta)
        edited += (updated + shift)[:, v.mapping]
        prior += (view["raw"] + shift)[:, v.mapping]
        shallow += s[v.k:, v.mapping]
    j = bank["joint"][len(ids):]
    weight = .25 * len(vs)
    out = .25 * shallow + weight * j
    return {"v2": (.75 - weight) * edited + out, "v2late": (.75 - weight) * prior + out, "oldwrite": edited,
            "oldprior": prior, "sparseonly": .75*edited + .25*shallow, "sparse": shallow, "joint": j}


def _frontier(vs: list[View], data: dict, z: Tensor, raw: Tensor) -> dict:
    y = data["labels"][data["ids"]]
    edited = torch.zeros_like(raw)
    for v in vs:
        with inject(v, deltas(v, z, y)):
            edited += v.forward()[:, v.mapping]
    s = z[len(y):]
    out = dict(vo=edited, alone=s)
    for step in range(1, 10):
        a = step/10.
        for tag, pre in (("late", raw), ("both", edited)):
            out[f"{tag}_log{step}"] = (1-a)*pre + a*s
            out[f"{tag}_prob{step}"] = ((1-a)*pre.softmax(1) + a*s.softmax(1)).clamp_min(1.e-9).log()
    return out


# ---- Preserve the number of digits and true identities
def new_view(model, v: View, sample: Tensor, mapping: Tensor, ids: Tensor, original: Tensor) -> View:
    """Replace only the coding, leaving native column/row precision and the real budget fixed."""
    y = mapping[original].to(v.y.dtype)
    labels = y[ids][None]
    h = tiled_rows(model, sample[None], labels, CONFIG, "first")
    with torch.autocast("cuda"):
        a = v.pred.prepare_repr_cache(h[:, :v.k].clone(), labels)
    return View(v.pred, v.temperature, int(mapping.max()) + 1, y, mapping, h, a, v.k)


def optimize(similarity: np.ndarray, initial: np.ndarray, width: int) -> np.ndarray:
    """Deterministic pair exchange for expected code-coordinate overlap."""
    grid = initial.copy()
    n = len(grid)
    distance = np.arange(n)
    adj = ((distance[None] // width == distance[:, None] // width) |
           (distance[None] % width == distance[:, None] % width)).astype(float)
    sim = similarity + similarity.T
    np.fill_diagonal(sim, 0.)
    for turn in range(4):
        changed = False
        for i in range(n):
            gram = adj[grid[:, None], grid[None]]
            # For swapping i,j the pair (i,j) never changes.
            gain = ((sim - sim[i]) * (gram[i] - gram)).sum(1) - 2 * sim[i] * (1. - gram[i])
            j = gain.argmax()
            if gain[j] > 1.e-8:
                grid[i], grid[j] = grid[j], grid[i]
                changed = True
        if not changed:
            break
    return grid


def _coded(vs: list[View], data: dict, model, z: Tensor) -> dict:
    ids, y = data["ids"], data["labels"]
    c = int(y.max()) + 1
    if c <= 10:
        return {}
    base = np.random.default_rng(42).permutation(c)
    target = torch.cat((data["x"][ids], data["query"]))
    hot = F.one_hot(y[ids], c).float()
    s = (hot.T @ z[:len(ids)].softmax(1)).cpu().numpy()
    u = data["x"].float()
    truth = F.one_hot(y, c).float()
    means = truth.T @ u / truth.sum(0)[:, None]
    geo = torch.cdist(means, means)
    rbf = (-geo / geo.mean().clamp_min(.0001)).exp().cpu().numpy()
    out = Counter()
    for typ, width in (("square", int(np.ceil(np.sqrt(c)))), ("wide", 10)):
        for policy, code in (("fixed", base), ("similar", optimize(s, base, width)),
                             ("separate", optimize(-s, base, width)), ("centroid", optimize(rbf, base, width))):
            for i, digit in enumerate((code // width, code % width)):
                if typ == "square":
                    v = vs[i]
                    order = v.mapping[torch.as_tensor(np.argsort(base), device=y.device)]
                    mapping = order[torch.as_tensor(code, device=y.device)]
                else:
                    order = np.random.default_rng(42 + i).permutation(digit.max() + 1)
                    mapping = torch.as_tensor(order[digit], device=y.device)
                v = new_view(model, vs[i], target, mapping, ids, y)
                raw = v.forward()
                if typ == "square" and policy == "fixed":
                    if not torch.equal(mapping, vs[i].mapping) or not torch.allclose(v.h, vs[i].h, atol=.01, rtol=.002):
                        raise ValueError("Mismatched coding reference")
                prefix = f"{typ}/{policy}"
                out[prefix + "/raw"] += raw[:, mapping]
                for rule in ("vo", "label", "power"):
                    with inject(v, deltas(v, z, y[ids], rule)):
                        out[prefix + "/" + rule] += v.forward()[:, mapping]
            out[prefix + "/late"] = .5 * (out[prefix + "/raw"] + z[len(ids):])
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Use only the designated panel, with full seed checks."""
    if args.mode == "codeset" and data["meta"]["c"] <= 10:
        return {}
    bank = inputs(args, idx, data)
    out = old(vs, data, bank, raw)
    for name in args.source:
        z, _ = evidence(name, args, idx, data, bank, 0, vs[0])
        values = _frontier(vs, data, z, raw) if args.mode == "frontier" else _coded(vs, data, model, z)
        out.update({name + "/" + k: pred for k, pred in values.items()})
    return out
