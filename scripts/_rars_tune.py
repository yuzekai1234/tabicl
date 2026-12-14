"""Test whether short-table evidence is limited by how A calibrates the U statistics.

    bash scripts/run_rars_lab.sh fold1 12 calibration --source GNCEL
    bash scripts/run_rars_lab.sh fold2 12 cross --source GNCEL

The in-sample support arm measures bias and is explicitly excluded from method selection.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_energy import save_score, terms
from _rars_lab import View
from _rars_map import support
from tabicl._model._anchor_fold import FoldReadout


# ---- Class-symmetric calibration
def calibrate(
    t: Tensor,
    y: Tensor,
    counts: Tensor,
    order: Tensor,
    folds: int = 2,
    penalty: float = 24.,
    adjustment: str = "base",
    full: Tensor | None = None,
) -> Tensor:
    """Control the fold count, prior and ridge, preserving the same field for all queries."""
    k, c = len(order), t.size(1)
    out = t.new_zeros(t.shape[:2])
    for i in range(folds + 1):
        active = i < folds and folds > 1
        if active:
            parts = order.tensor_split(folds)
            fit = torch.cat([p for j, p in enumerate(parts) if i != j])
            held = parts[i]
            design = t[held]
        elif i == folds:
            fit = torch.arange(k, device=t.device)
            held = slice(k, None) if folds > 1 else slice(None)
            design = full if full is not None else t[held]
        else:
            continue
        z = t[fit]
        if adjustment in ("norm", "scale"):
            scale = z.var(0).mean(0).sqrt().clamp_min(.1)
            if adjustment == "scale":
                scale = scale.sqrt()
            z = z / scale
            design = design / scale
        estimator = FoldReadout.fit(z, y[fit], counts, k, penalty)
        if adjustment == "noskew":
            estimator.offset = (counts.float() + .5).log()
        if adjustment == "nonnegative":
            estimator.weight = estimator.weight.clamp_min(0.)
        out[held] = estimator.apply(design)
    return out


def alternate(t: Tensor, y: Tensor, counts: Tensor, perm: Tensor) -> dict:
    """Apply the same hidden labels to all candidate strengths."""
    out = {f"penalty_{j}": calibrate(t, y, counts, perm, penalty=j) for j in (1., 6., 24., 96., 384.)}
    out["insample"] = calibrate(t, y, counts, perm, folds=1)
    for j in (4, 8):
        out[f"folds_{j}"] = calibrate(t, y, counts, perm, folds=j)
    for key in ("norm", "scale", "noskew", "nonnegative"):
        out[key] = calibrate(t, y, counts, perm, adjustment=key)
    return out


def compute(x: Tensor, y: Tensor, dest: Tensor, c: int, seed: int, name: str) -> Tensor:
    """Concatenate U statistics in a constant order."""
    parts = terms(x, y, dest, c, seed, set(name))
    return torch.cat([parts[k] for k in name], -1)


def cross(data: dict, name: str) -> dict:
    """Contrast U-only, refit-on-N and out-of-fold reliability estimates."""
    x, y, dest, c, _, _, perm, all_y, ids = support(data)
    seed, k = data["meta"]["seed"], len(perm)
    z = compute(x, y, dest, c, seed, name)
    counts = torch.bincount(y, minlength=c)
    query = compute(data["x"].float(), all_y, dest[k:], c, seed, name)
    order = torch.randperm(len(y), device=x.device, generator=torch.Generator(device=x.device).manual_seed(seed))
    held, fit = order[:k], order[k:]
    w = compute(x[fit], y[fit], x[held], c, seed, name)
    if w.size(2) != z.size(2) or query.size(2) != z.size(2):
        raise ValueError("Projection dictionary width mismatch")
    u = FoldReadout.fit(w, y[held], torch.bincount(y[fit], minlength=c), k)
    refit = torch.cat((z[:k], query))
    out = {"u": u.apply(z), "refit": u.apply(refit), "across": calibrate(z, all_y[ids], counts, perm),
           "across_refit": calibrate(z, all_y[ids], counts, perm, full=query)}
    s = torch.cat((z[:k], w, z[k:]))
    target = torch.cat((all_y[ids], y[held]))
    for j in (2, 4):
        # Cross-fitted half of A plus independent U holdout used only as training inputs.
        a = z.new_empty(z.size(0), c)
        for i in range(j+1):
            parts = perm.tensor_split(j)
            take = torch.cat([p for h, p in enumerate(parts) if h != i] + [torch.arange(k, 2*k, device=x.device)])
            dest_ids = parts[i] if i < j else slice(k, None)
            head = FoldReadout.fit(s[take], target[take], torch.bincount(y[fit], minlength=c), 2*k)
            a[dest_ids] = head.apply(z[dest_ids])
        out[f"pooled{j}"] = a
        out[f"pooled{j}_refit"] = torch.cat((a[:k], head.apply(query)))
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Keep all field settings isolated from the evaluation labels."""
    if len(args.source) != 1:
        raise ValueError("One feature set required")
    if args.mode == "cross":
        archive = cross(data, args.source[0])
    else:
        x, y, dest, c, _, _, perm, labels, ids = support(data)
        stats = compute(x, y, dest, c, data["meta"]["seed"], args.source[0])
        archive = alternate(stats, labels[ids], torch.bincount(y, minlength=c), perm)
    return save_score(args, data, idx, vs, raw, archive)
