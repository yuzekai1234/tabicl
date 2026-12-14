"""Low-depth, linear and local sources of regression evidence.

Imported by _rars_reg_reader.py. A source is always fitted on one specified
training set. Its recipients have no role in learning scales, choosing
neighbors of other rows or selecting a model.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
import torch
from torch import Tensor

from _rars_reg_data import Table
from _rars_reg_kernels import local_scores
from _selective_shallow_flops import ReaderMeter
from tabicl._sklearn.preprocessing import TransformToNumerical


# ---- Fit every transform independently on its source
def _features(table: Table, source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Apply the native categorical encoder, keeping numeric precision until after centering."""
    encoder = TransformToNumerical()
    x = encoder.fit_transform(table.x.iloc[source])
    frame = pd.concat((table.x.iloc[target], table.query), ignore_index=True) if len(target) else table.query
    q = encoder.transform(frame)
    ncat = len(encoder.tfm_.transformers_[0][2])
    # Center in float64 before casting. For example, float32 may discard
    # all low bits of a high-offset time column.
    x, q = np.asarray(x, dtype=np.float64), np.asarray(q, dtype=np.float64)
    mean = x[:, ncat:].mean(axis=0)
    scale = x[:, ncat:].std(axis=0)
    scale[scale == 0] = 1.
    x[:, ncat:] = (x[:, ncat:] - mean) / scale
    q[:, ncat:] = (q[:, ncat:] - mean) / scale
    if not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError("Invalid shallow predictors")
    return x.astype(np.float32), q.astype(np.float32), ncat


def _design(x: Tensor, q: Tensor, ncat: int) -> tuple[Tensor, Tensor]:
    """Euclidean coordinates with equal mismatch distance for small unordered factors."""
    xx = torch.cat((x, q))
    groups = []
    for col in range(ncat):
        levels = x[:, col].unique()
        if 1 < len(levels) <= 128:
            groups.append((xx[:, col, None] == levels).float())
    num = x[:, ncat:]
    scale, center = torch.std_mean(num, dim=0, correction=0)
    keep = scale > 0
    if keep.any():
        z = (xx[:, ncat:][:, keep] - center[keep]) / scale[keep]
        groups.append(z.clamp(-8, 8))
    z = torch.cat(groups, 1) if groups else xx[:, :1] * 0.
    return z[:len(x)], z[len(x):]


# ---- Global linear maps and two additive bases
def _ridge(x: Tensor, q: Tensor, y: Tensor, penalty: float) -> Tensor:
    """Solve the smaller positive definite system. All intercepts are unpenalized."""
    target = y - y.mean(0)
    center = x.mean(0)
    a, b = x - center, q - center
    primal = a.size(1) < len(a)
    gram = a.T @ a if primal else a @ a.T
    gram.diagonal().add_(penalty * len(a))
    coeff = torch.linalg.solve(gram, a.T @ target if primal else target)
    return (b @ coeff if primal else (b @ a.T) @ coeff) + y.mean(0)


def _global_scores(
    x: Tensor,
    q: Tensor,
    y: Tensor,
    raw: Tensor,
    scale: float,
) -> dict[str, Tensor]:
    """Cover smooth, monotone-link and interaction signals with shared regularized fits."""
    x, q, y, raw = x.double(), q.double(), y.double(), raw.double()
    n, d = x.shape
    out = {"mean": y.mean().expand(len(q)), "ridge": _ridge(x, q, y, .1)}

    def fit(z: Tensor, target: Tensor, penalty: float) -> Tensor:
        std = z[:n].std(0, correction=0)
        use = std > 1e-9
        if not use.any():
            return target.mean(0).expand((len(q), *target.shape[1:]))
        z = z[:, use] / std[use]
        return _ridge(z[:n], z[n:], target, penalty)

    # A log response can be nearly additive in its original units. Limit the
    # exponent range even when the current response is unbounded.
    span = y.max() - y.min()
    rate = scale if span * scale <= 20. else float(8. / span.clamp_min(1e-8))
    linked = torch.exp((y - y.max()) * rate)
    linear = fit(raw, torch.stack((y, linked), 1), 1e-9)
    out["identity"] = linear[:, 0].clamp(y.min(), y.max())
    restored = y.max() + linear[:, 1].clamp_min(.9 * linked.min()).log() / rate
    out["exponential"] = restored.clamp(y.min(), y.max())

    z = torch.cat((x, q))
    if d > 30:
        strength = (x.T @ y).abs() / x.square().sum(0).clamp_min(1e-8).sqrt()
        z = z[:, strength.argsort(stable=True, descending=True)[:30]]
    i, j = torch.triu_indices(z.size(1), z.size(1), device=z.device)
    products = z[:, i] * z[:, j]
    positions = torch.linspace(.02, .98, 9, device=z.device, dtype=z.dtype)
    knots = torch.quantile(z[:n], positions, dim=0)
    ramps = torch.relu(z[:, None] - knots[None]).flatten(1)
    out["quadratic"] = fit(torch.cat((z, products), 1), y, .001).clamp(y.min(), y.max())
    out["additive"] = fit(torch.cat((z, ramps), 1), y, .0005).clamp(y.min(), y.max())
    return out


# ---- Interpolation along one feature, optionally within the levels of another
def _addresses(x: Tensor, q: Tensor) -> Tensor:
    """Produce train-defined sortable keys. Reserve a gap between adjacent groups."""
    counts = torch.as_tensor([len(col.unique()) for col in x.T], device=x.device)
    coarse = torch.where((counts > 1) & (counts <= min(1024, len(x) // 4)))[0][:12]
    continuous = torch.where(counts > 1)[0]
    values = torch.cat((x, q), 0).double()
    lo, hi = x.aminmax(dim=0)
    coord = ((values - lo) / (hi - lo).clamp_min(1e-7)).clamp(-.2, 1.2)
    if not len(continuous):
        return coord[:, :1]
    out = coord[:, continuous[:60]]
    if not len(coarse) or len(continuous) > 48:
        return out
    fine = continuous[counts[continuous] >= 4]
    group, pos = (a.flatten() for a in torch.meshgrid(coarse, fine, indexing="ij"))
    valid = group != pos
    if valid.any():
        edges = x[:, coarse].T.contiguous().sort(1).values.contiguous()
        keys = torch.searchsorted(edges, values[:, coarse].T.contiguous()).T.double()
        address = keys[:, torch.searchsorted(coarse, group[valid])] * 2. + coord[:, pos[valid]]
        out = torch.cat((out, address), dim=1)
    return out


def _interpolate(x: Tensor, y: Tensor, q: Tensor) -> Tensor:
    """Average tied values. Otherwise interpolate between the enclosing observations."""
    grid, order = torch.sort(x.T.contiguous(), dim=1, stable=True)
    labels = y[order]
    dest = q.T.contiguous()
    lo = torch.searchsorted(grid, dest)
    hi = torch.searchsorted(grid, dest, right=True)
    left, right = (lo - 1).clamp_min(0), lo.clamp_max(len(x) - 1)
    x0, x1 = grid.gather(1, left), grid.gather(1, right)
    y0, y1 = labels.gather(1, left), labels.gather(1, right)
    weight = ((dest - x0) / (x1 - x0).clamp_min(1e-12)).clamp(0., 1.)
    linear = y0 + weight * (y1 - y0)
    prefix = torch.nn.functional.pad(labels.double().cumsum(1), (1, 0))
    repeated = (prefix.gather(1, hi) - prefix.gather(1, lo)) / (hi - lo).clamp_min(1)
    return torch.where(hi > lo, repeated, linear).T


def _ordered(x: Tensor, q: Tensor, y: Tensor, seed: int) -> dict[str, Tensor]:
    """Choose the interpolation coordinates with a holdout internal to the source."""
    if x.size(1) > 64:
        strength = ((x - x.mean(0)).T @ y).abs() / x.std(0, correction=0).clamp_min(1e-6)
        cols = strength.argsort(descending=True, stable=True)[:48]
        x, q = x[:, cols], q[:, cols]
    n = len(x)
    idx = torch.randperm(n, generator=torch.Generator(device=x.device).manual_seed(seed), device=x.device)
    audit, fit = idx[:max(1, n // 4)], idx[max(1, n // 4):]
    coords = _addresses(x, q)
    losses = []
    for part in coords.split(64, dim=1):
        guess = _interpolate(part[fit], y[fit], part[audit])
        losses.append((guess - y[audit, None]).square().mean(0))
    chosen = torch.cat(losses).argsort(stable=True)[:6]
    value = _interpolate(coords[:n, chosen], y, coords[n:, chosen])
    return {"order": value[:, 0], "order_pool": value.mean(1)}


# ---- Share one depth-six trajectory across the three boosting candidates
def _trees(x: np.ndarray, y: np.ndarray, q: np.ndarray, seed: int, work: Counter) -> dict[str, np.ndarray]:
    from catboost import CatBoostRegressor

    if np.ptp(y) == 0. or not np.ptp(x, axis=0).any():
        zeros = np.full(len(q), y.mean())
        return dict(boost64=zeros, boost224=zeros, boost768=zeros, extra=zeros)
    rounds = (64, 224, 768)
    depth = 6
    booster = CatBoostRegressor(
        iterations=rounds[-1], depth=depth, learning_rate=.09, l2_leaf_reg=2, border_count=128,
        rsm=min(1., 48 / x.shape[1]), task_type="CPU", random_seed=seed, loss_function="RMSE",
        allow_writing_files=False, thread_count=3, verbose=False,
    )
    booster.fit(x, y)
    out = {f"boost{end}": booster.predict(q, ntree_end=end, thread_count=3) for end in rounds}
    trees = ExtraTreesRegressor(n_estimators=96, max_features=min(40, x.shape[1]), random_state=seed, n_jobs=3)
    trees.fit(x, y)
    trees.n_jobs = 1  # Deterministic prediction reduction across trees.
    out["extra"] = trees.predict(q)
    # Tree training/search does not use the neural matrix-work convention.
    # Track its volume explicitly. The histogram count is a workload proxy.
    work["boost_hist_proxy"] += x.size * depth * rounds[-1]
    work["boost_read_proxy"] += len(q) * depth * sum(rounds)
    for tree in trees.estimators_:
        node = tree.tree_
        work["extra_nodes"] += node.node_count
        visits = int(node.n_node_samples.sum())
        work["extra_fit_visits"] += visits
        work["extra_feature_proxy"] += visits * min(40, x.shape[1])
        work["extra_read_bound"] += len(q) * (node.max_depth + 1)
    return out


@torch.no_grad()
def evaluate_sources(
    table: Table,
    train: np.ndarray,
    recipients: np.ndarray,
    seed: int,
    device: str,
) -> tuple[dict[str, Tensor], dict[str, int]]:
    """Fit on train and return candidate vectors at [recipients, query] in original units."""
    x, q, ncat = _features(table, train, recipients)
    center, scale = table.y[train].mean(), table.y[train].std() or 1.
    standardized = ((table.y[train] - center) / scale).astype(np.float32)
    work = Counter()
    meter = ReaderMeter()
    trees = _trees(x, standardized, q, seed, work)
    with meter.phase("prepare"):
        # Some tree estimators mark training arrays read-only.
        a, b, y = (torch.tensor(v, device=device) for v in (x, q, standardized))
        design, dest = _design(a, b, ncat)
        out = _global_scores(design, dest, y, torch.cat((a, b)), scale)
        out.update(_ordered(a, b, y, seed))
        out.update(local_scores(design, y, dest, seed, work))
        out.update({k: torch.as_tensor(v, device=device) for k, v in trees.items()})
    if not all(v.shape == (len(q),) and torch.isfinite(v).all() for v in out.values()):
        raise ValueError("Invalid reader output")
    work.update(meter.report()["total"])
    return {name: value.double() * scale + center for name, value in out.items()}, dict(work)
