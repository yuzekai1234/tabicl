"""Support-only distribution matching for study_rars_joint.py."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


# ---- Preserve the class histogram and reduce within-class mean embedding error
def thin(x: Tensor, labels: Tensor, base: Tensor, seed: int) -> tuple[Tensor, int]:
    """Exchange disjoint same-class pairs, accepting swaps that shrink the kernel mean error."""
    n, d = x.shape
    gen = torch.Generator(device=x.device).manual_seed(seed)
    z = ((x - x.mean(0)) / x.std(0).clamp_min(.01)).clamp(-3., 3.) / d**.5
    w = torch.randn(d, 128, device=x.device, generator=gen)
    v = z @ w
    # Squared Euclidean distance approximates a mixture of linear and RBF kernels.
    features = torch.cat((v, v.sin(), v.cos()), dim=1).cpu().numpy()
    y, init = labels.cpu().numpy(), base.cpu().numpy()
    rng = np.random.default_rng(seed)
    out = []
    cost = 2 * n * d * w.shape[1]
    for cls in np.unique(y):
        rows = np.where(y == cls)[0]
        active = init[y[init] == cls].copy()
        if len(active) == 0:
            continue
        pool = np.setdiff1d(rows, active)
        target = features[rows].mean(0) * len(active)
        error = features[active].sum(0) - target
        for _ in range(6):
            rng.shuffle(active)
            rng.shuffle(pool)
            for i in range(min(len(active), len(pool))):
                diff = features[pool[i]] - features[active[i]]
                if diff @ (2 * error + diff) < 0:
                    active[i], pool[i] = pool[i], active[i]
                    error += diff
                cost += 2 * len(diff)
        out.extend(active)
    ids = torch.as_tensor(sorted(out), device=x.device)
    if ids.unique().numel() != len(base) or not torch.equal(labels[ids].sort().values, labels[base].sort().values):
        raise ValueError("Changed class quota")
    return ids, cost
