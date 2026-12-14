"""Match the conditional distribution of each class in an exact local Gram matrix.

    bash scripts/run_rars_lab.sh move1 8 transport --source exact poly rank laplace axis mixed rff --args 0.5

Every proposal exchanges two training indices of the same class. The gradient
of the squared kernel mean discrepancy is updated after each accepted swap.
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from torch import Tensor

from _rars_lab import View
from _rars_quota import choose, prior
from _rars_selection_study import exchange, features
from _rars_spread import new_view
from _rars_thin import thin


# ---- Exact exchange update inside independent, randomly assigned strata
def _axis(x: Tensor) -> Tensor:
    n, d = x.shape
    ref = x.T.contiguous().sort(1).values
    a = torch.searchsorted(ref, x.T.contiguous())
    b = torch.searchsorted(ref, x.T.contiguous(), right=True)
    return ((a+b).float().T/n-1.) * (3./d)**.5


def _codes(x: Tensor, seed: int, dim: int = 128) -> Tensor:
    """A linear sketch of one-of-eight rank bins, independent across features."""
    n, d = x.shape
    freq = torch.Generator(device=x.device).manual_seed(seed)
    z = _axis(x)
    key = ((z * (d/3.)**.5 + 1.)*4).long().clamp(0, 7)
    h = torch.randn(d, 8, dim, generator=freq, device=x.device)
    out = x.new_zeros(n, dim)
    width = max(1, 2**22//(n*dim))
    for j in range(0, d, width):
        u = key[:, j:j+width]
        out += h[j:j+width][torch.arange(u.shape[1], device=x.device), u].sum(1)
    return out / ((dim*d)**.5)


def _kernel(x: Tensor, field: str) -> Tensor:
    g = x @ x.T
    norm = g.diagonal()
    s = (norm[:, None] + norm[None, :] - 2.*g).clamp_min(0)
    if field == "poly":
        return (g+1.).square()
    if field == "laplace":
        return (-s.sqrt()).exp()
    if field == "short":
        return (-2.*s).exp()
    if field == "linear":
        return g
    if field == "combo":
        return g + (-.5*s).exp()
    return (-.5*s).exp()


def _replace(gram: np.ndarray, keep: np.ndarray, rng: np.random.Generator, passes: int) -> np.ndarray:
    a = np.flatnonzero(keep)
    b = np.flatnonzero(~keep)
    n = len(keep)
    discrepancy = gram @ (keep.astype(np.float32) - np.float32(len(a)/n))
    diagonal = gram.diagonal()
    for _ in range(passes):
        rng.shuffle(a)
        rng.shuffle(b)
        for i in range(min(len(a), len(b))):
            u, v = a[i], b[i]
            change = 2.*(discrepancy[v]-discrepancy[u]) + diagonal[u] + diagonal[v] - 2.*gram[v, u]
            if change < -1.e-5:
                discrepancy += gram[v] - gram[u]
                a[i], b[i] = v, u
    return a


def match(x: Tensor, y: Tensor, base: Tensor, rule: str, seed: int, passes: int = 6) -> Tensor:
    """Minimize the finite-population discrepancy without seeing any query."""
    n, d = x.shape
    z = ((x-x.mean(0))/x.std(0).clamp_min(.01)).clamp(-3., 3.) / d**.5
    if rule == "locked":
        return thin(x, y, base, seed)[0]
    if rule == "rff":
        return exchange(features(z, seed, "multi"), y, base, seed, passes)
    if rule == "rank":
        z = _axis(x)
    if rule in ("axis", "mixed"):
        field = _codes(x, seed)
        z = field if rule == "axis" else torch.cat((z, field), 1)/2.**.5
    label, init = y.cpu().numpy(), base.cpu().numpy()
    chosen = np.zeros(n, dtype=bool)
    chosen[init] = True
    rng = np.random.default_rng(seed)
    output = []
    for cls in np.unique(label):
        a = init[label[init] == cls].copy()
        b = np.flatnonzero((label == cls) & ~chosen)
        if not len(a) or not len(b):
            output.extend(a)
            continue
        parts = int(np.ceil((len(a)+len(b))/4096))
        rng.shuffle(a)
        rng.shuffle(b)
        for first, second in zip(np.array_split(a, parts), np.array_split(b, parts)):
            rows = np.concatenate((first, second))
            g = _kernel(z[torch.as_tensor(rows, device=z.device)], rule).contiguous().cpu().numpy()
            selected = _replace(g, chosen[rows], rng, passes)
            output.extend(rows[selected])
    ids = torch.as_tensor(sorted(output), device=x.device, dtype=torch.long)
    if len(ids.unique()) != len(base) or not torch.equal(y[ids].sort().values, y[base].sort().values):
        raise ValueError("Unexpected sample")
    return ids


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Expose the effect of improving coverage before a fresh read is built."""
    x, y, seed = data["x"], data["labels"], data["meta"]["seed"]
    out = Counter()
    for power in args.args:
        init = choose(y, len(data["ids"]), seed, float(power))
        for tag in args.source:
            ids = match(x, y, init, tag, seed)
            sample = torch.cat((x[ids], data["query"]))
            for old in vs:
                v = new_view(model, old, sample, old.mapping, ids, y)
                out[f"{power}/{tag}"] += (v.forward() + prior(v.y, ids, v.c))[:, v.mapping]
    return out
