"""Use both ten-class alphabets and retain the joint posterior with soft marginal constraints.

    bash scripts/run_rars_lab.sh latin1 4 latin --panel bins1 --evidence bbank1 --source GNCELBR --args bbank1.CEA

For an unencoded task, the KL consensus reduces to a logit mixture. For two
digits, assess unconstrained native predictions as soft marginal observations.
All changes of label map are reported separately from each on/off comparison.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from torch import Tensor

from _rars_balance import signal
from _rars_binding import adapted
from _rars_curve import branches, weights
from _rars_lab import View
from _rars_probe import inputs
from _rars_quota import prior
from _rars_spread import new_view
from _rars_unpool import read


# ---- Balanced bipartite code, using both axes up to capacity
def layout(start: np.ndarray, overlap: np.ndarray | None, alphabet: int = 10) -> np.ndarray:
    """Generate distinct grid cells with bounded counts on each digit."""
    a = start % alphabet
    b = (a + start//alphabet) % alphabet
    cells = np.stack((a, b), 1)
    if overlap is None:
        return cells
    sim = overlap + overlap.T
    np.fill_diagonal(sim, 0.)
    for _ in range(4):
        for i in range(len(start)):
            adj = (cells[:, None] == cells[None]).any(2).astype(float)
            gain = ((sim-sim[i]) * (adj[i]-adj)).sum(1) - 2.*sim[i]*(1.-adj[i])
            best = gain.argmax()
            if gain[best] > 1.e-8:
                cells[[i, best]] = cells[[best, i]]
    return cells


def encoding(vs: list[View], data: dict, model, z: Tensor, method: str) -> list[View]:
    """Conditional variants have the same two raw forward passes and K identities."""
    if method in ("fixed", "wide", "square"):
        return adapted(model, vs, data, z, method)
    ids, labels = data["ids"], data["labels"]
    c, k = z.shape[1], len(ids)
    p = z[:k].softmax(1)
    overlap = (p.T @ p).cpu().numpy()
    if method == "sparse":
        overlap = None
    if method == "apart":
        overlap = -overlap
    grid = layout(np.random.default_rng(42).permutation(c), overlap)
    if len(np.unique(grid, axis=0)) != c or min(len(np.unique(w)) for w in grid.T) != 10:
        raise ValueError("Invalid sparse code")
    seq = torch.cat((data["x"][ids], data["query"]))
    result = []
    for j, d in enumerate(grid.T):
        order = np.random.default_rng(42+j).permutation(10)
        mapping = torch.as_tensor(order[d], device=seq.device)
        result.append(new_view(model, vs[j], seq, mapping, ids, labels))
    return result


# ---- Joint inference from noisy native marginals
def soft(vs: list[View], heads: list[Tensor], base: Tensor, weight: float, iters: int = 12) -> Tensor:
    """Mirror iteration for w KL(q||shallow) + (1-w) sum_j KL(q_j||native_j)."""
    n = len(vs)
    if n == 1:
        return heads[0][:, vs[0].mapping].lerp(base, weight)
    q = base.log_softmax(1)
    native = [score.log_softmax(1) for score in heads]
    for _ in range(iters):
        current = q.softmax(1)
        error = sum((s-v.project(current).clamp_min(1.e-15).log())[:, v.mapping] for v, s in zip(vs, native))
        q = (q + (weight*(base-q)+(1.-weight)*error)/(weight+n*(1.-weight))).log_softmax(1)
    return q


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Only evaluate additional arms for the 12 tables exceeding the original output alphabet."""
    if len(vs) == 1:
        return {}
    bank = inputs(args, idx, data)
    z, parts, widths, order = read(data, args.source[0])
    t = signal(args.args[0], args, idx, data, bank, vs[0])
    late = weights(data, z, t)["bias"]
    labels, ids = data["labels"], data["ids"]
    shift = prior(labels, ids, z.size(1))
    p, q = [(s-shift).softmax(1) for s in (z, t)]
    out = {"expert": late}
    for method in ("fixed", "wide", "square", "sparse", "overlap", "apart"):
        views = encoding(vs, data, model, .5*(z+t), method)
        pred = {}
        for v in views:
            adj = prior(v.y, ids, v.c)
            opts = branches(v, labels[ids], p, q, parts, widths, order)
            for key in ("off", "main", "both"):
                change = None if key == "off" else opts[key][None]
                pred.setdefault(key, []).append(v.forward(change)+adj)
        for key, heads in pred.items():
            deep = sum(s[:, v.mapping] for s, v in zip(heads, views))
            out[f"{method}/deep/{key}"] = deep
            for weight in (.4, .5, .6, .7, .8):
                out[f"{method}/plain{weight}/{key}"] = deep.lerp(late, weight)
                out[f"{method}/soft{weight}/{key}"] = soft(views, heads, late, weight)
    return out
