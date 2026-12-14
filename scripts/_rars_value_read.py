"""Training-only measurements for study_rars_value.py.

A = real rows retained for native ICL, U = all other training rows, N = A union U.
Each measurement has a class axis and is evaluated on recipients that do not
supply labels to that fit. The same map is used across the three populations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import torch
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from torch import Tensor
from torch.nn import functional as F

from tabicl._model._anchor_discriminant import ClassMoments
from tabicl._model._anchor_exact import KeyMemory, _screen
from tabicl._model._anchor_metric import SupportMap
from tabicl._model._metric import MetricMemory


@dataclass
class TreeWork:
    """Track tree structures, training row visits and prediction routes separately from matrix operations."""

    fits: int = 0
    trees: int = 0
    fit_rows_times_trees: int = 0
    predict_routes: int = 0
    predict_depth_bound: int = 0

    def charge(self, count: int, n: int, q: int, depth: int) -> None:
        """Account for one per-dataset estimator, including every cross-fit."""
        self.fits += 1
        self.trees += count
        self.fit_rows_times_trees += count * n
        self.predict_routes += count * q
        self.predict_depth_bound += count * q * depth


@dataclass
class Work:
    """External tree accounting, with both fitting and inference multiplicities."""

    boost: TreeWork = field(default_factory=TreeWork)
    extra: TreeWork = field(default_factory=TreeWork)


# ---- One coordinate per estimator, no test-time model choice
def _center(x: Tensor) -> Tensor:
    return x - x.mean(1, keepdim=True)


def _boost(x: Tensor, y: Tensor, query: Tensor, c: int, work: Work) -> Tensor:
    """Allow separate membership tests on low-cardinality columns without discarding their order."""
    mapper = SupportMap.fit(x, "indicator")

    def matrix(rows: Tensor) -> np.ndarray:
        flags = (rows[:, mapper.features] == mapper.markers).float()
        return np.ascontiguousarray(torch.cat((rows, flags), 1).cpu().numpy(), dtype=np.float32)

    train, test = matrix(x), matrix(query)
    loss = "MultiClassOneVsAll" if c > 10 else "MultiClass" if c > 2 else "Logloss"
    tree = CatBoostClassifier(
        iterations=320, depth=7, learning_rate=.1, loss_function=loss,
        rsm=min(1., 96 / train.shape[1]), l2_leaf_reg=3, random_seed=123, thread_count=2,
        allow_writing_files=False, verbose=False, border_count=128,
    )
    tree.fit(train, y.cpu().numpy())
    p = np.zeros((len(query), c))
    p[:, tree.classes_.astype(int)] = tree.predict_proba(test, thread_count=2)
    work.boost.charge(tree.tree_count_, len(x), len(query), 7)
    return _center(torch.as_tensor(np.log(p + .001 / c), dtype=torch.float32, device=x.device))


def _extra(x: Tensor, y: Tensor, query: Tensor, c: int, work: Work) -> Tensor:
    """The same fixed forest observation as the performance reference."""
    tree = ExtraTreesClassifier(n_estimators=64, n_jobs=1, random_state=123, max_depth=24, max_features="sqrt")
    tree.fit(x.cpu().numpy(), y.cpu().numpy())
    p = np.zeros((len(query), c))
    p[:, tree.classes_] = tree.predict_proba(query.cpu().numpy())
    work.extra.charge(len(tree.estimators_), len(x), len(query), 24)
    return _center(torch.as_tensor(np.log(p + .002 / c), dtype=torch.float32, device=x.device))


# ---- Conditional masses in continuous coordinates
def _distance(x: Tensor, y: Tensor) -> Tensor:
    return (x.square().sum(1, keepdim=True) + y.square().sum(1) - 2 * (x @ y.T)).clamp_min(0)


def _conditional(x: Tensor, labels: Tensor, dest: Tensor, gaussian: ClassMoments) -> Tensor:
    """Class-conditional density and local radius in the whitened coordinates of the same moments."""
    a, b = [((v.double() - gaussian.center) / gaussian.scale).float() for v in (x, dest)]
    estimates = []
    for j, mu in enumerate(gaussian.means.float()):
        transform = gaussian.factor[-1, j].float().T
        train = (a[labels == j][:8192] - mu) @ transform
        test = (b - mu) @ transform
        if not len(train):
            train = torch.zeros_like(mu[None])
        blocks = []
        for q in test.split(1024):
            dist = _distance(q, train)
            v = dist.topk(min(16, len(train)), largest=False).values
            stats = []
            for h in (.25, 1., 4.):
                logk = torch.logsumexp(-dist / (2 * h), 1) - dist.new_tensor(float(len(train))).log()
                stats.append(logk - .5 * gaussian.logdet[-1, j].float())
            stats.extend([-(v.mean(1) + 1.e-5).log(), -(v[:, 0] + 1.e-5).log()])
            blocks.append(torch.stack(stats, 1))
        estimates.append(torch.cat(blocks))
    return _center(_center(torch.stack(estimates, 1)).asinh())


def _radial(x: Tensor, y: Tensor, target: Tensor, c: int, seed: int) -> Tensor:
    """Mass at nested temperatures of one label-informed diagonal metric."""
    mapping = SupportMap.fit(x, "hybrid")
    memory = MetricMemory.fit(mapping.apply(x), y, c, seed, steps=16)
    scale = memory.precision.float().clamp_min(1.e-8).sqrt()
    query = ((mapping.apply(target).float() - memory.mean) / memory.scale).clamp(-6., 6.) * scale
    gen = torch.Generator(device=x.device).manual_seed(411)
    subset = torch.randperm(len(x), device=x.device, generator=gen)[:24576]
    bank = (memory.bank * scale)[subset]
    hot = F.one_hot(y[subset], c).float()
    prior = (hot.sum(0) + .5) / (len(hot) + .5 * c)
    pieces = []
    for q in query.split(512):
        d = _distance(q, bank)
        base = d.min(1, keepdim=True).values
        h = (d.mean(1, keepdim=True) - base).clamp_min(.00001)
        terms = []
        for a in (1., 4., 16., 64., 256.):
            mass = ((base - d) * (a / h)).exp() @ hot
            terms.append(_center((mass + prior).log()))
        pieces.append(torch.stack(terms, -1))
    return torch.cat(pieces)


# ---- Local class regression in a bounded Laplace basis
def _gradient_metric(
    x: Tensor, basis: Tensor, coefficient: Tensor, metric: Tensor,
) -> Tensor:
    """Trace-normalized fourth root of the derivative second moment of a Laplace expansion."""
    gen = torch.Generator(device=x.device).manual_seed(49)
    sample = x[torch.randperm(len(x), generator=gen, device=x.device)[:512]]
    ref = _map(sample, metric)
    dist = _distance(ref, basis).sqrt()
    deriv = (-dist).exp() / dist.clamp_min(.0001)
    deriv[dist < .001] = 0.
    cov = x.new_zeros(x.size(1), x.size(1))
    for part in coefficient.T.split(8):
        coeff = deriv[None] * part[:, None, :]
        gradient = (coeff @ basis - coeff.sum(-1, keepdim=True) * ref).flatten(0, 1)
        jacobian = _map(gradient, metric.T if metric.ndim == 2 else metric)
        cov += jacobian.T @ jacobian
    if len(cov) > 512:
        diag = cov.diagonal()
        return (diag / diag.mean().clamp_min(1.e-8) + .01).pow(.25)
    values, vectors = torch.linalg.eigh(cov)
    scale = (values.clamp_min(0) / values.mean().clamp_min(1.e-8) + .01).pow(.25)
    return (vectors * scale) @ vectors.T


def _map(x: Tensor, metric: Tensor) -> Tensor:
    return x @ metric if metric.ndim == 2 else x * metric


def _regression(x: Tensor, y: Tensor, dest: Tensor, c: int) -> Tensor:
    """Read three stages of a single input metric, sharing centers and labels across stages."""
    mapping = SupportMap.fit(x, "hybrid")
    fit, query = mapping.apply(x), mapping.apply(dest)
    loc, scale = fit.mean(0), fit.std(0).clamp_min(.001)
    a, b = [((w - loc) / scale).clamp(-4, 4) / fit.size(1)**.5 for w in (fit, query)]
    gen = torch.Generator(device=a.device).manual_seed(815)
    use = torch.randperm(len(a), device=a.device, generator=gen)[:3072]
    a = a[use]
    target = F.one_hot(y[use], c).float()
    mean = target.mean(0)
    metric = a.new_ones(a.size(1))
    scores = []
    for stage in range(3):
        basis = _map(a, metric)
        kernel = (-_distance(basis, basis).sqrt()).exp()
        kernel.fill_diagonal_(1.05)
        coef = torch.linalg.solve(kernel, target - mean)
        q = _map(b, metric)
        pred = torch.cat([(-_distance(chunk, basis).sqrt()).exp() @ coef for chunk in q.split(4096)]) + mean
        score = torch.stack((pred, (pred.clamp_min(0) + .01 / c).log(), 2. * torch.asinh(8. * (pred - mean))), 2)
        scores.append(_center(score))
        if stage < 2:
            metric = _gradient_metric(a, basis, coef, metric)
    return torch.cat(scores, 2)


# ---- Rank and equality cells
def _gain(codes: Tensor, y: Tensor, c: int) -> Tensor:
    """Log probability improvement with the scored label removed from the prior and its cell."""
    n = len(y)
    classes = torch.bincount(y, minlength=c).float()
    base = classes[y] / (n - 1 + c)
    source = torch.ones_like(codes, dtype=torch.float32)
    freq = source.new_zeros(len(codes), n * c).scatter_add_(1, codes * c + y, source)
    size = freq.view(len(codes), n, c).sum(2).gather(1, codes)
    true = freq.gather(1, codes * c + y)
    return ((true - 1 + 8 * base) / (size + 7) / base).log().mean(1)


def _address(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Use one missing-cell sentinel distinct from all training addresses."""
    ref = a.sort(1).values.contiguous()
    code = torch.searchsorted(ref, a.contiguous())
    at = torch.searchsorted(ref, b.contiguous())
    missed = ref.gather(1, at.clamp_max(a.shape[1] - 1)) != b
    return code, at.masked_fill(missed, a.shape[1])


def _box(x: Tensor, y: Tensor, q: Tensor, c: int, pairs: bool) -> tuple[Tensor, Tensor]:
    """Choose a partition per coordinate or pair by smoothed leave-one-out log score."""
    n, d = x.shape
    ref = x.T.contiguous().sort(1).values
    a = torch.searchsorted(ref, x.T.contiguous())
    b = torch.searchsorted(ref, q.T.contiguous())
    missing = ref.gather(1, b.clamp_max(n - 1)) != q.T
    if pairs:
        groups = torch.tensor(list(combinations(range(d), 2)), device=x.device, dtype=torch.long).reshape(-1, 2).T
    best, best_train, best_query = None, None, None
    for resolution in (0, 4, 16, 64):
        if resolution:
            ca = a * resolution // n
            cb = (b * resolution // n).clamp_max(resolution - 1)
        else:
            ca, cb = a, b.masked_fill(missing, n)
        if pairs:
            first, second = groups
            ca = ca[first] * (n + 1) + ca[second]
            cb = cb[first] * (n + 1) + cb[second]
        cx, cq = _address(ca, cb)
        score = _gain(cx, y, c)
        if best is None:
            best, best_train, best_query = score, cx, cq
        else:
            keep = (score > best)[:, None]
            best_train = torch.where(keep, cx, best_train)
            best_query = torch.where(keep, cq, best_query)
            best = torch.maximum(score, best)
    freq = x.new_zeros(len(best), (n + 1) * c)
    freq.scatter_add_(1, best_train * c + y, torch.ones_like(best_train, dtype=x.dtype))
    prior = (torch.bincount(y, minlength=c) + 1.) / (len(y) + c)
    votes = freq.view(len(best), n + 1, c).gather(1, best_query[..., None].expand(-1, -1, c))
    return best, _center((votes / prior + 8.).log().permute(1, 2, 0))


def _boxes(x: Tensor, y: Tensor, q: Tensor, c: int) -> tuple[Tensor, Tensor]:
    """Keep the eight most informative columns and up to eight of their pairwise cells."""
    width = max(1, 2**22 // (len(x) * c))
    one = [_box(a, y, b, c, False) for a, b in zip(x.split(width, 1), q.split(width, 1))]
    scores = torch.cat([p[0] for p in one])
    single = torch.cat([p[1] for p in one], -1)
    top = torch.argsort(scores, descending=True, stable=True)[:8]
    if len(top) > 1:
        gains, pair = _box(x[:, top], y, q[:, top], c, True)
        indices = torch.argsort(gains, descending=True, stable=True)[:8]
        pair = pair[..., indices]
    else:
        pair = single[..., :0]
    unary = single[..., top]
    return torch.cat((unary, pair), -1), torch.cat((unary[..., :4], pair[..., :4]), -1)


def _windows(x: Tensor, y: Tensor, dest: Tensor, c: int) -> Tensor:
    """Support-only rank-window mass, used solely in the larger ablation."""
    truth = F.one_hot(y, c).float()
    take = torch.argsort(_screen(x, truth), descending=True, stable=True)[:8]
    val, ix = torch.sort(x[:, take].T.contiguous())
    query = dest[:, take].T.contiguous()
    left = torch.searchsorted(val, query)
    right = torch.searchsorted(val, query, right=True)
    counts = F.pad(truth[ix].cumsum(1), (0, 0, 1, 0))
    result = []
    for width in (0, 2, 16, 128):
        bottom = (left - width).clamp_min(0)[..., None].expand(-1, -1, c)
        top = (right + width).clamp_max(len(x))[..., None].expand(-1, -1, c)
        mass = counts.gather(1, top) - counts.gather(1, bottom)
        result.append(_center((mass.permute(1, 2, 0) + 1. / c).log()))
    return torch.cat(result, 2)


# ---- Collect the same feature families on each disjoint training population
@torch.no_grad()
def measurements(
    x: Tensor,
    y: Tensor,
    dest: Tensor,
    classes: int,
    seed: int,
    pattern: str,
    work: Work,
) -> dict[str, Tensor]:
    """Collect requested statistics in original class coordinates.

    Parameters
    ----------
    x, y : Tensor
        The reference partition, the sole source of empirical statistics.
    dest : Tensor
        Receiver features. They are never pooled to fit preprocessing or statistics.
    classes : int
        Size of the original training vocabulary, including any absent classes in a subfold.
    seed : int
        Seed for the local metric.
    pattern : str
        Measurements to charge and produce. T and X denote the two external tree observations.
    work : Work
        Per-call tree counters.
    """
    if set(pattern) - set("GNCERBLFTX") or x.ndim != 2 or len(x) != len(y) or dest.size(1) != x.size(1):
        raise ValueError("Invalid observation design")
    out = {}
    if "G" in pattern or "C" in pattern:
        gaussian = ClassMoments.fit(x, y, classes)
        if "G" in pattern:
            out["G"] = gaussian.read(dest)
        if "C" in pattern:
            out["C"] = _conditional(x, y, dest, gaussian)
    if "N" in pattern:
        out["N"] = _radial(x, y, dest, classes, seed)
    if "R" in pattern:
        out["R"] = _regression(x, y, dest, classes)
    if "E" in pattern:
        out["E"] = KeyMemory.fit(x, y, classes).read(dest)
    if "L" in pattern:
        out["L"] = _windows(x, y, dest, classes)
    if "B" in pattern or "F" in pattern:
        full, compact = _boxes(x, y, dest, classes)
        if "B" in pattern:
            out["B"] = full
        if "F" in pattern:
            out["F"] = compact
    if "T" in pattern:
        out["T"] = _boost(x, y, dest, classes, work)[:, :, None]
    if "X" in pattern:
        out["X"] = _extra(x, y, dest, classes, work)[:, :, None]
    return out


def held_out(
    x: Tensor,
    y: Tensor,
    classes: int,
    seed: int,
    pattern: str,
    work: Work,
) -> dict[str, Tensor]:
    """Cross-fit entirely inside U, with no appearances by A or Q."""
    gen = torch.Generator(device=x.device).manual_seed(seed + 707)
    folds = torch.randperm(len(y), generator=gen, device=x.device).tensor_split(3)
    out = {}
    for i, held in enumerate(folds):
        train = torch.cat([v for j, v in enumerate(folds) if j != i])
        response = measurements(x[train], y[train], x[held], classes, seed, pattern, work)
        for key, values in response.items():
            if key not in out:
                out[key] = values.new_empty(len(y), classes, values.size(2))
            out[key][held] = values
        del response
    return out


def groups(observations: dict[str, Tensor], pattern: str, trees: str) -> list[Tensor]:
    """Group the same statistics, with a single joint channel for external log probabilities."""
    if not set(trees).issubset({"T", "X"}) or not pattern:
        raise ValueError("Invalid tree or measurement specification")
    fields = [observations[key] for key in pattern]
    tree = torch.cat([observations[t] for t in trees], 2) if trees else fields[0][..., :0]
    return fields + [tree]
