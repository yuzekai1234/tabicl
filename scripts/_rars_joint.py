"""Original-class evidence for frozen selective prediction. See study_rars_joint.py."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.ensemble import ExtraTreesClassifier
from torch import Tensor

from _selective_shallow_flops import ReaderMeter


# ---- A bounded kernel bank plus two tree posteriors
@dataclass
class Bill:
    """Dense contractions and separate solve and tree workloads."""

    matrix: int = 0
    solve: int = 0
    trees: int = 0
    routes: int = 0


def _local(x: Tensor, y: Tensor, q: Tensor, c: int, bill: Bill) -> list[Tensor]:
    """Use a bounded reference set for search and a smaller principal block for ridge."""
    m = min(16384, len(x))
    take = torch.randperm(len(x), generator=torch.Generator(device=x.device).manual_seed(411), device=x.device)[:m]
    x, y = x[take], y[take]
    x0, scale = x.mean(0), x.std(0).clamp_min(1.e-4)
    a, b = [((z - x0) / scale).clamp(-4, 4) / x.size(1)**.5 for z in (x, q)]
    result = []
    target = torch.nn.functional.one_hot(y, c).float()
    # Covariance-aware evidence, bounded to avoid wide feature-space solves.
    if a.shape[1] <= 512:
        centered = target - target.mean(0)
        gram = a.T @ a
        strength = gram.diagonal().mean().clamp_min(.0001)
        gram.diagonal().add_(.01 * strength)
        ridge = torch.linalg.solve(gram, a.T @ centered)
        linear = b @ ridge + target.mean(0)
        centroid = (target.T @ a) / target.sum(0).clamp_min(1)[:, None]
        noise = a - centroid[y]
        gram = noise.T @ noise
        gram.diagonal().add_(.1 * strength)
        lda = torch.linalg.solve(gram, centroid.T) * m
        discrim = (b @ lda - .5 * (centroid * lda.T).sum(1)).clamp(-40, 40)
        discrim += (target.sum(0) + 1).log()
    else:
        linear = discrim = None
    if m <= 3072:
        g = (a.square().sum(1)[:, None] + a.square().sum(1) - 2 * (a @ a.T)).clamp_min(0)
        g.fill_diagonal_(0.)
        base = target.mean(0)
        mat = (-g.sqrt()).exp()
        mat.diagonal().add_(.04)
        beta = torch.linalg.solve(mat, target - base)
        smooth = (-g).exp()
        smooth.diagonal().add_(.05)
        gamma = torch.linalg.solve(smooth, target - base)
    for block in b.split(2048):
        dist = (a.square().sum(1) + block.square().sum(1, keepdim=True) - 2 * (block @ a.T)).clamp_min(0)
        v, i = dist.topk(64, largest=False)
        parts = []
        for count in (4, 32):
            w = (v[:, :count] + 1.e-5).reciprocal()
            p = block.new_zeros((len(block), c)).scatter_add_(1, y[i[:, :count]], w / w.sum(1, keepdim=True))
            parts.append((p + .02 / c).log())
        if linear is not None:
            start = len(result) * 2048
            parts.extend([4 * linear[start:start+len(block)], discrim[start:start+len(block)]])
        if m <= 3072:
            parts.append(4 * ((-dist).exp() @ gamma + base))
            ridge = (-dist.sqrt()).exp() @ beta + base
            parts.extend([4 * ridge, (ridge.clamp_min(0) + .02 / c).log()])
        result.append(torch.stack(parts, -1))
    return list(torch.cat(result).unbind(2))


def _trees(x: np.ndarray, y: np.ndarray, q: np.ndarray, c: int, bill: Bill) -> list[np.ndarray]:
    outputs = []
    for model in (
        CatBoostClassifier(iterations=150, learning_rate=.13, depth=6,
                           loss_function="MultiClassOneVsAll" if c > 10 else "MultiClass" if c > 2 else "Logloss",
                           rsm=min(1., 80 / x.shape[1]), l2_leaf_reg=2, random_seed=123,
                           thread_count=3, allow_writing_files=False, verbose=False, border_count=64),
        ExtraTreesClassifier(n_estimators=64, n_jobs=1, random_state=123, max_depth=24, max_features="sqrt"),
    ):
        model.fit(x, y)
        p = np.zeros((len(q), c))
        if isinstance(model, CatBoostClassifier):
            p[:, model.classes_.astype(int)] = model.predict_proba(q, thread_count=3)
            trees = model.tree_count_
        else:
            p[:, model.classes_] = model.predict_proba(q)
            trees = len(model.estimators_)
        bill.trees += trees
        bill.routes += (len(x) + len(q)) * trees
        outputs.append(np.log(p + .002 / c))
    return outputs


def bank(x: Tensor, y: Tensor, q: Tensor, c: int) -> tuple[np.ndarray, Bill]:
    """Fit only on supplied support. Score without pooling any query rows."""
    meter, bill = ReaderMeter(), Bill()
    with meter.phase("metric"):
        local = _local(x, y, q, c, bill)
    cost = meter.report()["total"]
    bill.matrix, bill.solve = cost.get("matmul", 0), cost.get("solve", 0)
    trees = _trees(x.cpu().numpy(), y.cpu().numpy(), q.cpu().numpy(), c, bill)
    return np.stack(trees + [z.cpu().numpy() for z in local], axis=-1), bill


# ---- Prior-relative original-class logit calibration
def calibrate(
    z: np.ndarray, y: np.ndarray, test: np.ndarray, population: np.ndarray, bill: Bill,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate nonnegative likelihood-ratio powers with a fixed prior and ridge."""
    c, d = z.shape[1:]
    prior = np.log((population + .5) / (population.sum() + .5 * c))
    freq = np.bincount(y, minlength=c)
    mass = population[y] / freq[y]
    mass /= mass.mean()
    a = (z - prior[:, None]).reshape(-1, d)
    idx = np.arange(len(y))
    init = np.full(d, .4 / (d - 2))
    init[:2] = .35, .25

    def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
        lp = log_softmax((a @ w).reshape(-1, c) + prior, axis=1)
        diff = np.exp(lp)
        diff[idx, y] -= 1
        grad = (diff * mass[:, None]).ravel() @ a
        bill.matrix += 4 * a.size
        return -(lp[idx, y] * mass).sum() + 2 * ((w - init)**2).sum(), grad + 4 * (w - init)

    fit = minimize(objective, init, jac=True, method="L-BFGS-B", bounds=[(0., 3.)] * d)
    bill.matrix += 2 * test.size
    return prior + (test - prior[:, None]) @ fit.x, fit.x


def evidence(
    x: Tensor, y: Tensor, ids: Tensor, c: int, query: np.ndarray, seed: int,
) -> tuple[Tensor, Tensor, Bill, list]:
    """Split the anchor audit so its own outcomes never fit a receiving half's readout."""
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[ids] = False
    z, bill = bank(x[mask], y[mask], x[ids], c)
    size = min(z.shape[2], query.shape[2])
    z, query = z[..., :size], query[..., :size]
    labels = y[ids].cpu().numpy()
    counts = torch.bincount(y[mask], minlength=c).cpu().numpy()
    order = np.random.default_rng(seed).permutation(len(ids))
    left, right = np.array_split(order, 2)
    scores = np.empty((len(ids) + len(query), c))
    for dest, src in ((left, right), (right, left)):
        scores[dest], _ = calibrate(z[src], labels[src], z[dest], counts + np.bincount(labels[src], minlength=c), bill)
    scores[len(ids):], weights = calibrate(z, labels, query, counts + np.bincount(labels, minlength=c), bill)
    return (torch.as_tensor(scores, device=x.device, dtype=torch.float32),
            torch.as_tensor(order, device=x.device), bill, weights.tolist())


# ---- Query-only calibration used with the independent sparse write path
def read_joint(
    x: Tensor,
    y: Tensor,
    ids: Tensor,
    c: int,
    query: np.ndarray,
) -> tuple[Tensor, Bill, list[float]]:
    """Use anchors as honest audit rows for the complement, then apply powers to the full-data fit."""
    mask = torch.ones_like(y, dtype=torch.bool)
    mask[ids] = False
    z, bill = bank(x[mask], y[mask], x[ids], c)
    size = min(z.shape[2], query.shape[2])
    population = torch.bincount(y, minlength=c).cpu().numpy()
    scores, weights = calibrate(z[..., :size], y[ids].cpu().numpy(), query[..., :size], population, bill)
    return torch.as_tensor(scores, device=x.device, dtype=torch.float32), bill, weights.tolist()
