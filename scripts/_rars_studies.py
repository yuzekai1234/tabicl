"""Exploratory RARS evidence and intervention worker for _rars_lab.py.

    bash scripts/run_rars_lab.sh bank1 12 bank --panel panel01
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from torch import Tensor

import _rars_joint as joint
import _rars_lab as lab
from _rars_lab import RUNS, paper, work, View


def _scores(z: np.ndarray, v: Tensor) -> Tensor:
    return torch.as_tensor(z, dtype=torch.float32, device=v.device)


# ---- Costly development controls are cached only for paired comparisons
def _bank(data: dict, idx: int, args: argparse.Namespace) -> dict:
    meta = data["meta"]
    k, c, seed = meta["k"], meta["c"], meta["seed"]
    x, y, ids, q = (data[key] for key in ("x", "labels", "ids", "query"))
    paper.sources.Source = paper.Screen
    support = torch.ones_like(y, dtype=torch.bool)
    support[ids] = False
    target = torch.cat((x[ids], q))
    u, bill = joint.bank(x[support], y[support], target, c)
    f, full_bill = joint.bank(x, y, q, c)
    size = min(u.shape[-1], f.shape[-1])
    ids_np = ids.cpu().numpy()
    labels = y[ids].cpu().numpy()
    counts = torch.bincount(y[support], minlength=c).cpu().numpy()
    order = np.random.default_rng(seed).permutation(k)
    left, right = np.array_split(order, 2)
    z = np.empty((len(target), c))
    for dest, src in ((left, right), (right, left)):
        z[dest], _ = joint.calibrate(u[src, :, :size], labels[src], u[dest, :, :size],
                                     counts + np.bincount(labels[src], minlength=c), bill)
    z[k:], w = joint.calibrate(u[:k, :, :size], labels, f[..., :size],
                               counts + np.bincount(labels, minlength=c), bill)
    archive = dict(key=meta["key"], assigned=meta["assigned"], u=_scores(u, x), full=_scores(f, x),
                   joint=_scores(z, x), weights=_scores(w, x), order=torch.as_tensor(order, device=x.device))
    scores = dict(cat=_scores(u[k:, :, 0], x), extra=_scores(u[k:, :, 1], x),
                  cat_full=_scores(f[:, :, 0], x), extra_full=_scores(f[:, :, 1], x), joint=_scores(z[k:], x))
    sparse, old, ref = [], 0., 0.
    for item in data["views"]:
        mapping = item["mapping"]
        t = argparse.Namespace(x=x, query=q, y=item["y"], c=item["raw"].shape[1])
        src, s, reader = paper.sources.prepare(t, ids, seed, "sparse")
        sparse.append(dict(s=s, order=src.order))
        old = old + s[k:, mapping]
        ref = ref + item["raw"][:, mapping]
    archive["sparse"] = sparse
    scores.update(sparse=old, raw=ref)
    torch.save(archive, RUNS / args.name / f"{idx}.pt")
    return dict(**meta, scores=lab.metrics(scores, data["actual"]))


def run(args: argparse.Namespace, idx: int, data: dict, model, temp: float) -> dict:
    """Produce a single deterministic row per task and study."""
    if args.mode == "fresh":
        from _rars_fresh import assemble
        return assemble(args, idx, data, model, temp)
    if args.mode == "bank":
        return _bank(data, idx, args)
    from _rars_probe import probe
    return probe(args, idx, data, model, temp)
