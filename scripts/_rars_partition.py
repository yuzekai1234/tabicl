"""Extract a direct path and a smoothed class-mass path from the same recursive partition.

    bash scripts/run_rars_lab.sh path1 8 partition --panel half1 --evidence hbank1 --source GNCELB GNCF

Uses one held-out U fit of a symmetric tree sequence. The ICL model never changes.
Both trajectory and occupancy share exactly the same sequence of partition indices.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from catboost import CatBoostClassifier
from torch import Tensor

from _rars_balance import signal
from _rars_lab import RUNS, View
from _rars_map import center, support
from _rars_probe import inputs
from _rars_reduce import score
from _rars_tune import calibrate


# ---- One partition fit
def _distribution(model, q: np.ndarray, c: int, steps: int, device) -> Tensor:
    p = model.predict_proba(q, ntree_end=steps, thread_count=2)
    pred = torch.zeros(len(q), c, device=device)
    pred[:, np.asarray(model.classes_, dtype=np.int64)] = torch.tensor(p, dtype=pred.dtype, device=device)
    return pred


def _profile(leaf: Tensor, y: Tensor, c: int, depth: int, limits: tuple) -> tuple:
    """Two sufficient summaries, a geometric and an arithmetic pool across the tree sequence."""
    n, d = leaf.shape
    k, m = len(y), n-len(y)
    prior = (torch.bincount(y, minlength=c).float()+.5) / (k+.5*c)
    count = 2**depth
    width = max(1, min(16, 2**23//(m*c)))
    a, b = prior.new_zeros((m, c)), prior.new_zeros((m, c))
    means, logs = [], []
    for first, last in zip((0, *limits[:-1]), limits):
        for block in leaf[:, first:last].split(width, 1):
            r = block.shape[1]
            key = block.long() + count*torch.arange(r, device=y.device)
            code = (key[:k]*c + y[:, None]).flatten()
            freq = prior.new_zeros(r*count*c).scatter_add_(0, code, prior.new_ones(len(code)))
            votes = freq.reshape(r*count, c)[key[k:]]
            p = (votes + prior) / (votes.sum(2, keepdim=True) + 1.)
            a += p.sum(1)
            b += p.log().sum(1)
        means.append(center((a/last).log()))
        logs.append(center(b/last))
    return torch.stack(means, 2), torch.stack(logs, 2)


def read(data: dict, depth: int) -> dict:
    """Use only omitted responses for partition induction. Fit the read on A with two held-out folds."""
    x, y, q, c, _, _, order, labels, ids = support(data)
    epochs = (16, 64, 256)
    booster = CatBoostClassifier(iterations=epochs[-1], depth=depth, learning_rate=.1,
                                 loss_function="MultiClassOneVsAll" if c>10 else "MultiClass" if c>2 else "Logloss",
                                 rsm=min(1., 80/x.shape[1]), l2_leaf_reg=2, random_seed=123, thread_count=2,
                                 allow_writing_files=False, verbose=False, border_count=64)
    train = np.ascontiguousarray(x.cpu().numpy(), dtype=np.float32)
    test = np.ascontiguousarray(q.cpu().numpy(), dtype=np.float32)
    booster.fit(train, y.cpu().numpy())
    leaf = booster.calc_leaf_indexes(np.concatenate((train, test)), thread_count=2)
    leaf = torch.as_tensor(leaf.astype(np.int32), device=x.device)
    limits = tuple(sorted({min(s, booster.tree_count_) for s in epochs}))
    votes = [_distribution(booster, test, c, j, x.device) for j in limits]
    curve = torch.stack([center((p + .002/c).log()) for p in votes], -1)
    mean, log = _profile(leaf, y, c, depth, limits)
    hist = torch.bincount(y, minlength=c)
    scores = {"raw": curve[..., -1]}
    for name, t in (("mean", mean), ("occ", torch.cat((mean, log), 2)), ("path", curve),
                    ("all", torch.cat((mean, log, curve), 2))):
        scores[name] = calibrate(t, labels[ids], hist, order, adjustment="norm")
    return scores


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Provide direct-only and matched additive interventions with and without the extra field."""
    depth = int(args.args[0]) if args.args else 6
    bank = inputs(args, idx, data)
    signals = read(data, depth)
    torch.save(dict(**signals, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    pairs = dict(stages=("path", "occ"), tree=("raw", "mean"), full=("all", "all"))
    for src in args.source:
        signals[src] = signal(src, args, idx, data, bank, vs[0])
        for target in ("all", "path", "raw"):
            pairs[src + "/" + target] = src, target
    out = {name + "/alone": z[len(data["ids"]):] for name, z in signals.items()}
    for key, (left, peer) in pairs.items():
        for path, z in score(vs, data, raw, signals[left], signals[peer]).items():
            out[key + "/" + path] = z
    return out
