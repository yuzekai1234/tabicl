"""Local evidence in the learned metric of the original RARS readers.

Run on A800 through study_rars_neighborhood.py or study_rars_reg_neighborhood.py.
Both the training set and the feature map are specific to the reference fold.
"""

from __future__ import annotations

from collections import Counter
import math

import torch
from torch import Tensor
import torch.nn.functional as F

from _rars_reg_kernels import MAX_DIM, _metrics, _square_dist
from _rars_value_read import _center, _distance, _gradient_metric, _map
from study_rars_value import phase
from tabicl._model._anchor_metric import SupportMap


# ---- Same neighborhood and constrained estimate for one-hot and continuous labels
MAIN = ("add", "replace", "smooth", "flat")
MODES = ("old", *MAIN, "duplicate")
CAP, SIZE, NEIGHBORS = 6144, 4096, 64


def blocks(x: Tensor, q: Tensor) -> list[tuple[Tensor, Tensor]]:
    """Route each query using the first principal direction estimated from x only."""
    n, d = x.shape
    if n <= CAP:
        return [(torch.arange(n, device=x.device), torch.arange(len(q), device=x.device))]
    centered = x - x.mean(0)
    axis = centered.square().sum(0).argmax()
    direction = F.one_hot(axis, d).to(x)
    for _ in range(2):
        v = centered.T @ (centered @ direction)
        direction = v / v.norm().clamp_min(1.e-20)
    values, order = (x @ direction).sort(stable=True)
    count = math.ceil(n/SIZE)
    edges = torch.arange(1, count, device=x.device)*n//count
    groups = torch.searchsorted(values[edges], q @ direction)
    margin = n//(4*count)
    return [(order[max(0, n*j//count-margin):n*(j+1)//count+margin], torch.where(groups == j)[0])
            for j in range(count)]


def nearby(x: Tensor, y: Tensor, q: Tensor, mode: str) -> Tensor:
    """Solve for weights, reusing the same geometry for all target coordinates."""
    if mode not in ("add", "smooth", "flat") or y.ndim != 2 or len(y) != len(x) or not len(y):
        raise ValueError("Missing reference or invalid local rule")
    x, y, q = x.double(), y.double(), q.double()
    out = y.new_full((len(q), y.size(1)), math.nan)
    for take, recv in blocks(x, q):
        if not len(recv):
            continue
        a, b = x[take], y[take]
        k = min(NEIGHBORS, len(a))
        chunk = min(512, max(1, 2**23//max(len(a), k*a.size(1), k*b.size(1))))
        for index in recv.split(chunk):
            z = q[index]
            idx = _square_dist(z, a).topk(k, dim=1, largest=False, sorted=True).indices
            diff = a[idx]-z[:, None]
            r = diff.square().sum(2)
            h = r.amax(1, keepdim=True).clamp_min(1.e-12)
            labels = b[idx]
            if mode == "smooth":
                out[index] = ((-4.*r/h).softmax(1)[:, None] @ labels).squeeze(1)
            else:
                pair = (r[:, :, None]+r[:, None]-2.*(diff @ diff.mT)).clamp_min_(0.)
                kernel = (-pair/h[:, None]).exp()
                kernel.diagonal(dim1=-2, dim2=-1).add_(.01)
                weights = torch.linalg.solve_ex(kernel, (-r/h).exp().unsqueeze(-1)).result
                center = labels.mean(1, keepdim=True)
                out[index] = (center + weights.mT @ (labels-center)).squeeze(1)
    if not torch.isfinite(out).all():
        raise ValueError("Unsolved neighborhood")
    return out


# ---- Task adapters. Stage-3 geometry is shared with the original kernel calculation.
def _continuous(x: Tensor, y: Tensor, q: Tensor, seed: int, work: Counter) -> tuple[Tensor, Tensor, Tensor]:
    if x.size(1) > MAX_DIM:
        corr = ((x - x.mean(0)).T @ y).abs()/x.std(0, correction=0).clamp_min(1e-6)
        top = corr.argsort(descending=True, stable=True)[:MAX_DIM]
        x, q = x[:, top], q[:, top]
    x, q = x.double(), q.double()
    transforms, _ = _metrics(x, y.double(), seed, work)
    return x, q, transforms[-1]


def _discrete(x: Tensor, y: Tensor, q: Tensor, c: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    mapping = SupportMap.fit(x, "hybrid")
    train, query = mapping.apply(x), mapping.apply(q)
    loc, scale = train.mean(0), train.std(0).clamp_min(.001)
    a, b = [((w-loc)/scale).clamp(-4, 4)/train.size(1)**.5 for w in (train, query)]
    gen = torch.Generator(device=a.device).manual_seed(815)
    use = torch.randperm(len(a), device=a.device, generator=gen)[:3072]
    sample, target = a[use], F.one_hot(y[use], c).float()
    mean = target.mean(0)
    metric = sample.new_ones(sample.size(1))
    for _ in range(2):
        basis = _map(sample, metric)
        kernel = (-_distance(basis, basis).sqrt()).exp()
        kernel.fill_diagonal_(1.05)
        coef = torch.linalg.solve(kernel, target - mean)
        metric = _gradient_metric(sample, basis, coef, metric)
    return a, b, metric, mean


def extract(x: Tensor, y: Tensor, q: Tensor, c: int, seed: int, bills: dict) -> dict[str, Tensor]:
    """Return three candidate observations for the same receivers without any calibration labels."""
    work, readings = Counter(), {}
    with phase(bills, "metric"):
        if c:
            a, b, metric, prior = _discrete(x, y, q, c)
            target = F.one_hot(y, c).float()
        else:
            a, b, metric = _continuous(x, y, q, seed, work)
            target = y[:, None]
    bills["metric"]["triangular"] = work["triangular"]
    with phase(bills, "transform"):
        p, t = _map(a, metric), _map(b, metric)
    for name in ("add", "smooth", "flat"):
        with phase(bills, name):
            pred = nearby(a, target, b, name) if name == "flat" else nearby(p, target, t, name)
            if c:
                v = pred.float()
                readings[name] = _center(torch.stack(
                    (v, (v.clamp_min(0)+.01/c).log(), 2.*torch.asinh(8.*(v-prior))), 2))
            else:
                readings[name] = pred.flatten()
    return readings


def extend(x: Tensor, readings: dict[str, Tensor], mode: str, pos: int, width: int) -> Tensor:
    """Replace an old coordinate or append one new coordinate at the end of its group."""
    if mode not in MODES or pos < 0 or width <= 0 or pos+width > x.size(-1):
        raise ValueError("Unknown coordinate")
    if mode == "old":
        return x
    if mode == "duplicate":
        new = x[..., pos:pos+width]
    else:
        new = readings["add" if mode == "replace" else mode]
        if new.ndim+1 == x.ndim:
            new = new[..., None]
    if new.shape != (*x.shape[:-1], width):
        raise ValueError("Wrong shape")
    if mode == "replace":
        return torch.cat([x[..., :pos], new, x[..., pos+width:]], -1)
    return torch.cat((x, new), -1)
