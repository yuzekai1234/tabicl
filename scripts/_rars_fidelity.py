"""Balance retained examples under exact single-column events and their products.

    bash scripts/run_rars_lab.sh fidelity1 4 fidelity --panel panel01 --args 0.5

The objective is class-conditional kernel mean discrepancy. Hamming measures
cell co-membership without a random projection. Coverage adds higher orders
by increasing the exponent on this Gram matrix. Work only on training rows.
"""

from __future__ import annotations

import argparse
from collections import Counter
from typing import Iterator

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_lab import View
from _rars_quota import choose, prior
from _rars_spread import new_view
from _rars_transport import _axis, _codes, _replace


# ---- Event and metric kernels
def strata(y: Tensor, base: Tensor, seed: int, size: int = 4096) -> Iterator[tuple]:
    """Keep the same strata and initial quota for every feature geometry."""
    rng = np.random.default_rng(seed)
    label, init = y.cpu().numpy(), base.cpu().numpy()
    chosen = np.zeros(len(label), dtype=bool)
    chosen[init] = True
    for c in np.unique(label):
        a = init[label[init] == c].copy()
        b = np.flatnonzero((label == c) & ~chosen)
        rng.shuffle(a)
        rng.shuffle(b)
        parts = int(np.ceil((len(a)+len(b))/size))
        for first, second in zip(np.array_split(a, parts), np.array_split(b, parts)):
            rows = np.concatenate((first, second))
            yield rows, chosen[rows], int(rng.integers(1, 2**31-1))


def _distance(x: Tensor) -> Tensor:
    g = x @ x.T
    return (g.diagonal()[None]+g.diagonal()[:, None]-2.*g).clamp_min(0.)


def kernels(x: Tensor, rows: Tensor, z: Tensor, rank: Tensor, codes: Tensor, targets: set) -> Iterator[tuple]:
    """Inexpensive class kernels, always reusing the same within-class indices."""
    if "sketch" in targets:
        yield "sketch", (-.5*_distance(codes[rows])).exp()
    d = x.size(1)
    half = ((rank[rows]*(d/3.)**.5+1.)*.5).clamp(0., .999999)
    count = F.one_hot((half*8.).long(), 8).flatten(1).float()
    ham = (count @ count.T)/d
    yield "event", (ham-1.).exp()
    yield "pure", ham.square()
    yield "sparse", ((ham-1.)*4.).exp()
    continuous = (-.25*(_distance(z[rows])+_distance(rank[rows]))).exp()
    yield "sum", (ham-1.).exp()+continuous
    yield "product", (ham-1.).exp()*continuous
    yield "ramp", ham+continuous+ham*continuous
    if "nested" in targets:
        soft = torch.zeros_like(ham)
        for m in (2, 4, 16):
            cube = F.one_hot((half*m).long(), m).flatten(1).float()
            soft += (cube @ cube.T)/d
        yield "nested", ((soft+ham)*.25-1.).exp()


def choices(x: Tensor, y: Tensor, base: Tensor, seed: int, names: list[str]) -> dict:
    """Produce K distinct sorted IDs after identical within-class proposal schedules."""
    z = ((x-x.mean(0))/x.std(0).clamp_min(.01)).clamp(-3., 3.)/x.size(1)**.5
    rank = _axis(x)
    codes = _codes(x, seed) if "sketch" in names else x
    selected = {name: [] for name in names}
    for rows, initial, key in strata(y, base, seed):
        if not initial.any() or initial.all():
            for values in selected.values():
                values.extend(rows[initial])
            continue
        ids = torch.as_tensor(rows, device=x.device)
        for name, gram in kernels(x, ids, z, rank, codes, set(names)):
            if name in selected:
                pick = _replace(gram.contiguous().cpu().numpy(), initial, np.random.default_rng(key), 6)
                selected[name].extend(rows[pick])
    output = {}
    for tag, chosen in selected.items():
        ids = torch.as_tensor(sorted(chosen), device=y.device)
        if len(ids.unique()) != len(base) or not torch.equal(y[ids].sort().values, y[base].sort().values):
            raise ValueError("Unexpected retained rows")
        output[tag] = ids
    return output


# ---- Selection-only screen
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """No learned reader or output gate is permitted to affect these comparisons."""
    x, y, seed = data["x"], data["labels"], data["meta"]["seed"]
    init = choose(y, len(data["ids"]), seed, float(args.args[0]))
    names = ["sketch", "event", "pure", "sparse", "sum", "product", "ramp", "nested"]
    out = Counter()
    for tag, ids in choices(x, y, init, seed, names).items():
        sample = torch.cat((x[ids], data["query"]))
        for old in vs:
            v = new_view(model, old, sample, old.mapping, ids, y)
            out[tag] += (v.forward()+prior(v.y, ids, v.c))[:, v.mapping]
    return out
