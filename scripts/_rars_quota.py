"""Test class quotas without changing K, code, selection loss or decoder.

    bash scripts/run_rars_lab.sh mass1 12 quota --source thin --args 0.0 0.5 0.75 1.0 1.25
"""

from __future__ import annotations

import argparse
from collections import Counter

import numpy as np
import torch
from torch import Tensor

from _rars_lab import View
from _rars_spread import new_view
from _rars_thin import thin


# ---- Equal cost and nonempty complement for represented classes
def choose(y: Tensor, k: int, seed: int, power: float) -> Tensor:
    """Bound minority depletion while changing the allocation exponent."""
    y0 = y.cpu().numpy()
    counts = np.bincount(y0)
    cap = np.maximum(1, counts // 2)
    if k < len(counts) or cap.sum() < k:
        raise ValueError("Infeasible class allocation")
    weight = counts.astype(float)**power
    lo, hi = 0., float(k)
    for _ in range(48):
        scale = (hi + lo) * .5
        if np.clip(scale*weight, 1., cap).sum() >= k:
            hi = scale
        else:
            lo = scale
    target = np.clip(lo*weight, 1., cap)
    use = np.floor(target).astype(int)
    for _ in range(k-int(use.sum())):
        use[np.argmax(np.where(use < cap, target - use, -np.inf))] += 1
    rng = np.random.default_rng(seed)
    selected = [rng.choice(np.flatnonzero(y0 == c), number, replace=False) for c, number in enumerate(use)]
    result = torch.as_tensor(np.sort(np.concatenate(selected)), device=y.device)
    if len(result.unique()) != k:
        raise ValueError("Incorrect budget")
    return result


def prior(y: Tensor, ids: Tensor, c: int) -> Tensor:
    """Smoothed label-shift correction used on the same native vocabulary."""
    total = torch.bincount(y.long(), minlength=c)
    active = torch.bincount(y[ids].long(), minlength=c)
    weight = ((total + 1.) / (active + 1.)).log()
    return weight - weight.mean()


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Measure the consequence of exposing more rare labels to the frozen encoder."""
    x, labels = data["x"], data["labels"]
    seeds = data["meta"]["seed"]
    k = len(data["ids"])
    out = Counter()
    for key in args.args:
        init = choose(labels, k, seeds, float(key))
        ids = thin(x, labels, init, seeds)[0]
        target = torch.cat((x[ids], data["query"]))
        for original in vs:
            v = new_view(model, original, target, original.mapping, ids, labels)
            pred = v.forward()
            correction = prior(v.y, ids, v.c)
            for w in (0., .5, 1., 1.5):
                out[f"rho{key}_{w}"] += (pred + w*correction)[:, v.mapping]
    return out
