"""Minimize expected code disagreement or conditional total correlation on A only.

    bash scripts/run_rars_lab.sh code1 12 encoding --source fold1.penalty_1.0
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_basis import deltas, inject
from _rars_lab import View
from _rars_probe import inputs
from _rars_spread import new_view, optimize
from _rars_transfer import evidence


# ---- Geometry of two-digit representations
def entropy_code(x: Tensor, initial: np.ndarray, width: int) -> np.ndarray:
    """Minimize the sum of conditional marginal entropies, preserving all class identities."""
    chosen = torch.randperm(len(x), generator=torch.Generator(device=x.device).manual_seed(27), device=x.device)
    p = x[chosen[:1024]].T.contiguous()
    idx = torch.as_tensor(initial.copy(), device=x.device)
    n = len(idx)
    def h(t: Tensor) -> Tensor:
        return -(t * t.clamp_min(1.e-9).log()).sum(-1)
    for _ in range(3):
        for i in range(n):
            delta = p - p[i]
            objective = 0.
            for code in (idx // width, idx % width):
                total = p.new_zeros((10, p.shape[1])).index_add_(0, code, p)
                mass, base = total[code], total[code[i:i+1]]
                diff = h(base + delta) + h(mass - delta) - h(base) - h(mass)
                objective = objective + torch.where(code == code[i], 0., diff)
            j = int(objective.argmin())
            if float(objective[j]) < -1.e-4:
                idx[i], idx[j] = idx[j].clone(), idx[i].clone()
    return idx.cpu().numpy()


def mapping_set(z: Tensor, y: Tensor, width: int) -> dict:
    """Candidate label layouts before the native permutation."""
    p = z[:len(y)].softmax(-1)
    hot = F.one_hot(y, p.shape[1]).float()
    adj = hot.T @ p
    mass = hot.sum(0)
    scale = torch.outer(mass, mass).clamp_min(1.).sqrt()
    fixed = np.random.default_rng(42).permutation(len(mass))
    return dict(base=fixed, confusion=optimize(adj.cpu().numpy(), fixed, width),
                macro=optimize((adj/scale).cpu().numpy(), fixed, width),
                overlap=optimize((p.T @ p).cpu().numpy(), fixed, width),
                posterior=entropy_code(p, fixed, width))


def native_maps(views: list[View], code: np.ndarray, width: int) -> list[Tensor]:
    """Preserve the original digit shuffles whenever the two radix sizes are unchanged."""
    c = len(code)
    result = []
    base = np.random.default_rng(42).permutation(c)
    for i, digits in enumerate((code // width, code % width)):
        if width == int(np.ceil(np.sqrt(c))):
            order = views[i].mapping[torch.as_tensor(np.argsort(base), device=views[i].h.device)]
            result.append(order[torch.as_tensor(code, device=order.device)])
        else:
            order = np.random.default_rng(42 + i).permutation(digits.max() + 1)
            result.append(torch.as_tensor(order[digits], device=views[i].h.device))
    return result


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Test codebook choices on the same real subset, prior and set of queries."""
    c = data["meta"]["c"]
    if c <= 10:
        return {}
    ids, labels = data["ids"], data["labels"]
    original = torch.cat((data["x"][ids], data["query"]))
    bank = inputs(args, idx, data)
    y = labels[ids]
    out = Counter()
    for source in args.source:
        z, _ = evidence(source, args, idx, data, bank, 0, vs[0])
        for grid, width in (("square", int(np.ceil(np.sqrt(c)))), ("wide", 10)):
            for tag, code in mapping_set(z, y, width).items():
                prefix = f"{source}/{grid}/{tag}"
                for old, m in zip(vs, native_maps(vs, code, width)):
                    v = new_view(model, old, original, m, ids, labels)
                    out[prefix + "/raw"] += v.forward()[:, m]
                    for rule, beta in (("vo", 1.), ("label", 1.), ("label", 2.)):
                        with inject(v, deltas(v, z * beta, y, rule)):
                            out[prefix + f"/{rule}{int(beta)}"] += v.forward()[:, m]
                out[prefix + "/late"] = .5 * (out[prefix + "/raw"] + z[len(ids):])
    return out
