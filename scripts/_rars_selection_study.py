"""Study which K real rows complement a shared value-space update.

    bash scripts/run_rars_lab.sh sample1 12 sample --source base locked easy hard soft cautious radial rank cov metric
    bash scripts/run_rars_lab.sh selected1 12 selected --source base locked soft --args GNCEL
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from torch import Tensor

from _rars_basis import deltas, inject
from _rars_energy import produce
from _rars_lab import View
from _rars_map import distance
from _rars_spread import new_view
from tabicl._model._anchor_fold import FoldGeometry


# ---- Real-row exchange under a fixed histogram
def exchange(feature: Tensor, label: Tensor, base: Tensor, seed: int, num: int, pref: Tensor | None = None) -> Tensor:
    """Minimize classwise discrepancy with an optional additive row score."""
    y, initial = label.cpu().numpy(), base.cpu().numpy()
    x = feature.cpu().numpy()
    score = np.zeros(len(y), dtype=np.float32) if pref is None else pref.cpu().numpy()
    unit = (x*x).sum(1).mean()
    rng = np.random.default_rng(seed)
    ids = []
    for c in np.unique(y):
        all_rows = np.flatnonzero(y == c)
        pivot = initial[y[initial] == c].copy()
        if not len(pivot):
            continue
        pool = np.setdiff1d(all_rows, pivot)
        error = x[pivot].sum(0) - len(pivot) * x[all_rows].mean(0)
        for _ in range(num):
            rng.shuffle(pivot)
            rng.shuffle(pool)
            for j in range(min(len(pivot), len(pool))):
                diff = x[pool[j]] - x[pivot[j]]
                loss = diff @ (2 * error + diff) - unit * (score[pool[j]] - score[pivot[j]])
                if loss < 0:
                    pivot[j], pool[j] = pool[j], pivot[j]
                    error += diff
        ids.extend(pivot)
    chosen = torch.as_tensor(sorted(ids), device=label.device)
    if len(chosen.unique()) != len(base) or not torch.equal(label[chosen].sort().values, label[base].sort().values):
        raise ValueError("Changed the real class budget")
    return chosen


def confidence(x: Tensor, y: Tensor, seed: int) -> Tensor:
    """Local agreement excluding the row itself. No queries, learned class index or external outcomes."""
    n = len(y)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    pool = torch.randperm(n, generator=rng, device=x.device)[:16384]
    out = []
    ids = torch.arange(n, device=x.device)
    for part in ids.split(1024):
        d = distance(x[part], x[pool])
        d.masked_fill_(part[:, None] == pool, torch.inf)
        value, index = d.topk(16, largest=False)
        w = (-value / value[:, -1:].clamp_min(.0001)).exp()
        out.append((w * (y[pool[index]] == y[part, None])).sum(1) / w.sum(1).clamp_min(1.e-5))
    return torch.cat(out)


def features(z: Tensor, seed: int, rule: str, dim: int = 128) -> Tensor:
    """Preserve the same number of projected coordinates in the primary controls."""
    w = torch.randn(z.size(1), dim, generator=torch.Generator(device=z.device).manual_seed(seed), device=z.device)
    u = z @ w
    if rule == "radial":
        return torch.cat((u.sin(), u.cos()), 1)
    if rule == "cov":
        return torch.cat((u, u.square(), u.cos()), 1)
    if rule == "marginal":
        return torch.cat((z, (z * z.shape[1]**.5).sin()/z.shape[1]**.5, (z * z.shape[1]**.5).cos()/z.shape[1]**.5), 1)
    if rule == "multi":
        return torch.cat([part for s in (1., 3., 9.) for part in ((s*u).sin(), (s*u).cos())], 1)
    return torch.cat((u, u.sin(), u.cos()), dim=1)


def candidates(data: dict, names: list[str]) -> dict:
    """Return ordered support indices for each fixed policy."""
    x, y = data["x"], data["labels"]
    seed, base = data["meta"]["seed"], data["base"]
    z = ((x-x.mean(0))/x.std(0).clamp_min(.01)).clamp(-3., 3.) / x.size(1)**.5
    basic = features(z, seed, "locked")
    scale = dict(easy=2., hard=-2., soft=.5, cautious=-.5, confident=5., difficult=-5.)
    if set(names) & set(scale):
        agree = confidence(z, y, seed)
    out = {}
    for rule in names:
        if rule == "base":
            out[rule] = base
        elif rule == "locked":
            out[rule] = data["ids"]
        elif rule in scale:
            out[rule] = exchange(basic, y, base, seed, 6, agree * scale[rule])
        else:
            u = z
            if rule == "rank":
                sorted_x = x.T.sort(1).values
                a = torch.searchsorted(sorted_x, x.T.contiguous())
                b = torch.searchsorted(sorted_x, x.T.contiguous(), right=True)
                u = (((a+b).T / len(x)) - 1.) * (3. / x.size(1))**.5
            elif rule == "unit":
                u = z / z.norm(dim=1, keepdim=True).clamp_min(.1)
            elif rule == "metric":
                g = FoldGeometry.fit(x, y, data["meta"]["c"], seed, "none", 16, False)
                m = g.calibration.memory
                u = m.bank * (m.precision / m.precision.sum()).clamp_min(0.).sqrt()
            out[rule] = exchange(features(u, seed, rule), y, base, seed, 16 if rule == "long" else 6)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare matched shallow, late and no-fusion variants on the chosen real rows."""
    arms = Counter()
    y = data["labels"]
    for name, ids in candidates(data, args.source).items():
        sample = torch.cat((data["x"][ids], data["query"]))
        if args.mode == "selected":
            archive = produce(dict(data, ids=ids), args.args)
        else:
            archive = {}
        for old in vs:
            v = new_view(model, old, sample, old.mapping, ids, y)
            arms[name] += v.forward()[:, v.mapping]
            for tag, z in archive.items():
                for rule in ("vo", "label"):
                    change = deltas(v, z, y[ids], rule)
                    with inject(v, change):
                        arms[f"{name}_{tag}/{rule}"] += v.forward()[:, v.mapping]
        for tag, z in archive.items():
            arms[f"{name}_{tag}/alone"] = z[len(ids):]
            arms[f"{name}_{tag}/late"] = .5 * (arms[name] + z[len(ids):])
    return arms
