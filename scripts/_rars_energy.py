"""Calibrate nested empirical class masses with one shared set of coefficients.

    bash scripts/run_rars_lab.sh en1 12 energy --source GN GNC GNE GNCQ GNCEL GNCEQ GNCELQ

All candidate features in this file are computed from U, with no exposed labels in A.
"""

from __future__ import annotations

import argparse
from itertools import combinations

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_basis import deltas, inject
from _rars_density import _conditional, _one_dim, _radial
from _rars_lab import RUNS, View
from _rars_map import center, fold_estimate, support
from tabicl._model._anchor_discriminant import ClassMoments
from tabicl._model._anchor_exact import KeyMemory, _screen
from tabicl._model._anchor_fold import FoldGeometry


# ---- Rank partitions with empirical marginal likelihood
def quantiles(x: Tensor, q: Tensor, bins: int) -> tuple[Tensor, Tensor]:
    """Bin only from support counts. Ties map to the same bin in any batch."""
    ref = x.T.contiguous().sort(1).values
    def assign(values: Tensor) -> Tensor:
        index = torch.searchsorted(ref, values.T.contiguous())
        return (index * bins // len(x)).clamp_max(bins-1).T.contiguous()
    return assign(x), assign(q)


def partitions(x: Tensor, y: Tensor, q: Tensor, c: int, bins: int, width: int = 6) -> tuple[Tensor, Tensor]:
    """Condition on projected rank boxes in one and two dimensions."""
    n = len(x)
    truth = F.one_hot(y, c).float()
    prior = (truth.sum(0) + .5) / (n + .5 * c)
    a, b = quantiles(x, q, bins)
    score = _screen(a, truth)
    keep = torch.argsort(score, descending=True, stable=True)[:width]
    a, b = a[:, keep], b[:, keep]
    out = []
    for i, j in [(j, None) for j in range(len(keep))] + list(combinations(range(len(keep)), 2)):
        address, index = a[:, i], b[:, i]
        if j is not None:
            address = address * bins + a[:, j]
            index = index * bins + b[:, j]
        cells = q.new_zeros((bins * (1 if j is None else bins), c))
        cells.index_add_(0, address, truth)
        out.append(center((cells[index] / prior + 16.).log()))
    z = torch.stack(out, 2)
    return z[..., :len(keep)], z[..., len(keep):]


def terms(raw: Tensor, y: Tensor, dest: Tensor, c: int, seed: int, keys: set) -> dict[str, Tensor]:
    """Expose local and parametric density limits to the same supervised read."""
    overall = ClassMoments.fit(raw, y, c)
    parts = {"G": overall.read(dest)}
    if "E" in keys:
        parts["E"] = KeyMemory.fit(raw, y, c).read(dest)
    if "C" in keys:
        parts["C"] = _conditional(raw, y, dest, overall)
    if "L" in keys:
        parts["L"] = _one_dim(raw, y, dest, c)
    if "N" in keys:
        metric = FoldGeometry.fit(raw, y, c, seed, "none", 16, False).calibration
        scale = metric.memory.precision.float().clamp_min(1.e-8).sqrt()
        a = metric.memory.bank
        b = ((metric.mapping.apply(dest).float() - metric.memory.mean) / metric.memory.scale).clamp(-6., 6.)
        parts["N"] = _radial(a*scale, y, b*scale, c)
    if keys & set("QUPI"):
        limits = (4, 16, 64)
        boxes = [partitions(raw, y, dest, c, bins) for bins in limits]
        parts["Q"] = torch.cat([z for pair in boxes for z in pair], -1)
        parts["U"] = torch.cat([pair[0] for pair in boxes], -1)
        parts["P"] = torch.cat([pair[1] for pair in boxes], -1)
        parts["I"] = torch.cat(boxes[1], -1)
    return parts


def produce(data: dict, sources: list[str]) -> dict[str, Tensor]:
    """Calibrate only on honest held-out A labels."""
    raw, y, dest, c, _, _, perm, labels, ids = support(data)
    parts = terms(raw, y, dest, c, data["meta"]["seed"], set("".join(sources)))
    counts = torch.bincount(y, minlength=c)
    return {src: fold_estimate(torch.cat([parts[s] for s in src], -1), labels, ids, counts, perm) for src in sources}


def score(vs: list[View], z: Tensor, y: Tensor, raw: Tensor) -> dict[str, Tensor]:
    """Compare signed first-block updates against late mixing on the same evidence."""
    k = vs[0].k
    out = {"alone": z[k:], "late": .5 * (raw + z[k:])}
    for key, temp, alpha in (("vo", 1., 1.), ("power", 1.5, 1.), ("pre", 1., 1.), ("twice", 1., 1.5)):
        value = torch.zeros_like(raw)
        for v in vs:
            change = deltas(v, z * temp, y) * alpha
            if key == "pre":
                pred = v.forward(change)
            else:
                with inject(v, change):
                    pred = v.forward()
            value += pred[:, v.mapping]
        out[key] = value
    return out


def save_score(args: argparse.Namespace, data: dict, idx: int, vs: list[View], raw: Tensor, archive: dict) -> dict:
    """Keep the source separate from all queried model results."""
    torch.save(dict(**archive, key=data["meta"]["key"], assigned=data["meta"]["assigned"]), RUNS / args.name / f"{idx}.pt")
    out = {}
    y = data["labels"][data["ids"]]
    for name, z in archive.items():
        out.update({name + "/" + k: v for k, v in score(vs, z, y, raw).items()})
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Evaluate only the prescribed arms."""
    return save_score(args, data, idx, vs, raw, produce(data, args.source))
