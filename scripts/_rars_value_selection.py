"""Select real rows from the support for study_rars_value.py.

Use via the benchmark driver. Each accepted swap decreases the squared class-kernel
mean discrepancy within its stratum. The selector is independent of all query data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class Selection:
    """Initial draw, final ordered IDs and the matrix work of the swap search."""

    initial: Tensor
    ids: Tensor
    matrix: int
    swaps: int
    discrepancy_change: float


# ---- Class allocation
def _quota(counts: np.ndarray, k: int) -> np.ndarray:
    """Take a square-root allocation with at least one representative of each class."""
    cap = np.maximum(1, counts // 2)
    if counts.min() < 1 or not len(counts) <= k <= cap.sum():
        raise ValueError("Infeasible allocation for an exactly quarter-sized class-covering support")
    weights = counts.astype(float)**.5
    lo, hi = 0., float(k)
    for _ in range(48):
        scale = (hi + lo) * .5
        if np.clip(scale * weights, 1., cap).sum() >= k:
            hi = scale
        else:
            lo = scale
    targets = np.clip(lo * weights, 1., cap)
    quota = np.floor(targets).astype(int)
    for _ in range(k - int(quota.sum())):
        quota[np.argmax(np.where(quota < cap, targets - quota, -np.inf))] += 1
    if quota.sum() != k or np.any(quota > cap):
        raise ValueError("Invalid class quotas")
    return quota


def _sketch(x: Tensor, seed: int, width: int = 128) -> Tensor:
    """Encode rank midpoints as independent Gaussian vectors per feature and quantile bin."""
    n, d = x.shape
    gen = torch.Generator(device=x.device).manual_seed(seed)
    values = x.T.contiguous()
    ref = values.sort(1).values
    left = torch.searchsorted(ref, values)
    right = torch.searchsorted(ref, values, right=True)
    # Keep the development rounding order at exact bin boundaries.
    centered = ((left + right).float().T / n - 1.) * (3. / d)**.5
    bins = ((centered * (d / 3.)**.5 + 1.) * 4).long().clamp(0, 7)
    codes = torch.randn(d, 8, width, generator=gen, device=x.device)
    out = x.new_zeros(n, width)
    batch = max(1, 2**22 // (n * width))
    for j in range(0, d, batch):
        part = bins[:, j:j + batch]
        pos = torch.arange(part.size(1), device=x.device)
        out += codes[j:j + batch][pos, part].sum(1)
    return out / (width * d)**.5


# ---- Discrete exchange in a bounded stratum
def _exchange(
    x: Tensor, initial: np.ndarray, generator: np.random.Generator,
) -> tuple[np.ndarray, int, float]:
    """Apply exact pairwise objective changes to the initial discrepancy vector."""
    gram = x @ x.T
    norm = gram.diagonal()
    dist = (norm[:, None] + norm[None, :] - 2. * gram).clamp_min(0)
    kernel = (-.5 * dist).exp().contiguous().cpu().numpy()
    kept = np.flatnonzero(initial)
    unused = np.flatnonzero(~initial)
    coeff = initial.astype(np.float32) - np.float32(len(kept) / len(initial))
    residual = kernel @ coeff
    diagonal = kernel.diagonal()
    swaps, change = 0, 0.
    for _ in range(6):
        generator.shuffle(kept)
        generator.shuffle(unused)
        for j in range(min(len(kept), len(unused))):
            u, v = kept[j], unused[j]
            delta = 2. * (residual[v] - residual[u]) + diagonal[u] + diagonal[v] - 2. * kernel[v, u]
            if delta < -1.e-5:
                residual += kernel[v] - kernel[u]
                kept[j], unused[j] = v, u
                swaps += 1
                change += float(delta)
    return kept, swaps, change


@torch.no_grad()
def select(x: Tensor, y: Tensor, seed: int) -> Selection:
    """Choose ceil(n/4) unique real rows, in ascending original-index order.

    Parameters
    ----------
    x : Tensor
        Numeric features after fitting the same preprocessor as the full reference.
    y : Tensor
        Consecutive original class IDs in the entire training set.
    seed : int
        Dataset, split and draw specific seed from the benchmark protocol.

    Returns
    -------
    Selection
        The random draw and its class-count-preserving refinement, with a cost ledger.
    """
    if y.ndim != 1 or len(y) != len(x) or x.ndim != 2 or not x.is_floating_point() or not x.size(1):
        raise ValueError("Expected a floating point table and one training label per row")
    labels = y.cpu().numpy()
    counts = np.bincount(labels)
    k = (len(y) + 3) // 4
    quota = _quota(counts, k)
    rng = np.random.default_rng(seed)
    draws = [rng.choice(np.flatnonzero(labels == c), size, replace=False) for c, size in enumerate(quota)]
    initial = np.sort(np.concatenate(draws))
    feature = _sketch(x, seed)
    active = np.zeros(len(y), dtype=bool)
    active[initial] = True
    rng = np.random.default_rng(seed)
    selected, matrix, swaps, change = [], 0, 0, 0.
    for c, count in enumerate(counts):
        left = initial[labels[initial] == c].copy()
        right = np.flatnonzero((labels == c) & ~active)
        if not len(right):
            selected.extend(left)
            continue
        groups = int(np.ceil(count / 4096))
        rng.shuffle(left)
        rng.shuffle(right)
        for kept, rest in zip(np.array_split(left, groups), np.array_split(right, groups)):
            rows = np.concatenate((kept, rest))
            block = feature[torch.as_tensor(rows, device=x.device)]
            take, num, value = _exchange(block, active[rows], rng)
            selected.extend(rows[take])
            # One GPU Gram matrix and one CPU matrix-vector product.
            matrix += 2 * len(rows)**2 * (feature.size(1) + 1)
            swaps += num
            change += value
    chosen = np.sort(selected)
    if not (len(chosen) == len(np.unique(chosen)) == k and np.array_equal(np.bincount(labels[chosen]), quota)):
        raise ValueError("Real-row budget or class allocation changed during matching")
    return Selection(torch.as_tensor(initial, device=x.device), torch.as_tensor(chosen, device=x.device),
                     matrix, swaps, change)
