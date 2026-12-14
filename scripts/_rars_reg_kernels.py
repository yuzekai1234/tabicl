"""Cheap supervised coordinates for continuous RARS, computed per training split.

Use through _rars_reg_reader.evidence on A800. The gradient outer product
follows the recursive feature machine construction (arXiv:2212.13881).
Only a bounded subset is used to estimate the metric. The final neighbor
search always addresses the whole source set.
"""

from __future__ import annotations

from collections import Counter
import math

import torch
from torch import Tensor


# ---- Gaussian and local affine regression share the same 64-row Gram matrices
NEIGHBORS = 64
METRIC_SAMPLE = 1280
MAX_DIM = 320


def _square_dist(q: Tensor, x: Tensor) -> Tensor:
    return (q.square().sum(1, keepdim=True) + x.square().sum(1) - 2. * (q @ x.T)).clamp_min_(0.)


def _metrics(x: Tensor, y: Tensor, seed: int, work: Counter) -> tuple[list[Tensor], Tensor]:
    """Estimate successive feature metrics from label gradients in a bounded sample."""
    n, d = x.shape
    metric = torch.eye(d, dtype=x.dtype, device=x.device)
    generator = torch.Generator(device=x.device).manual_seed(seed)
    transforms = []
    for _ in range(3):
        ids = torch.randperm(n, device=x.device, generator=generator)[:METRIC_SAMPLE]
        a, target = x[ids], y[ids]
        z = a @ metric
        distance = _square_dist(z, z).sqrt_()
        width = distance.mean().clamp_min(1e-5)
        kernel = torch.exp(-distance / (2. * width))
        matrix = kernel.clone()
        matrix.diagonal().add_(.003)
        chol = torch.linalg.cholesky(matrix)
        alpha = torch.cholesky_solve((target - target.mean())[:, None], chol).flatten()
        # ReaderMeter observes the Cholesky factorization, but not cholesky_solve.
        work["triangular"] += 2 * len(ids) ** 2
        slope = torch.where(distance > 1e-6 * width, kernel / distance, 0.) * alpha[None]
        grad = (slope @ z - slope.sum(1, keepdim=True) * z) @ metric.T
        values, vectors = torch.linalg.eigh(grad.T @ grad)
        work["eigen"] += 9 * d ** 3
        energy = (values / values[-1].clamp_min(1e-15)).clamp(1e-5, 1.)
        metric = (vectors * energy.sqrt()) @ vectors.T
        transforms.append(metric)
    axis = vectors[:, -1]
    return transforms, axis


def _nearby(x: Tensor, y: Tensor, q: Tensor, weighted: bool) -> dict[str, Tensor]:
    """Local affine extrapolation and nonparametric interpolation without query pooling."""
    n, d = x.shape
    count = min(NEIGHBORS, n)
    chunk = max(1, min(1024, 2 ** 24 // max(n, d * count)))
    width = (2. * x.var(0, correction=0).sum()).clamp_min(1e-9)
    chunks = []
    for z in q.split(chunk):
        dist, ids = _square_dist(z, x).topk(count, largest=False, sorted=True)
        samples = y[ids]
        center = samples.mean(1, keepdim=True)
        residual = (samples - center).unsqueeze(-1)
        offset = x[ids] - z[:, None]
        radius = offset.square().sum(2)
        prod = offset @ offset.mT
        weights = (radius + .001 * radius.mean(1, keepdim=True) + 1e-10).rsqrt()
        weights = weights / weights.mean(1, keepdim=True)
        gram = prod / width + 1.
        gram.diagonal(dim1=1, dim2=2).add_(1e-4 / weights.square())
        coef = torch.linalg.solve_ex(gram, residual).result
        values = {"affine": center.flatten() + coef.sum((1, 2))}
        if not weighted:
            w = (dist[:, :8] + 1e-6 * width).rsqrt()
            values["nearest"] = samples[:, 0]
            values["near8"] = (samples[:, :8] * w).sum(1) / w.sum(1)
        else:
            pair = (radius[:, :, None] + radius[:, None] - 2. * prod).clamp_min_(0.)
            for name, power, rate, ridge in (("broad", 1., 1., 1e-7), ("fine", 1., 12., 3e-5),
                                              ("laplace", .5, .5, .001)):
                kernel = torch.exp(-rate * (pair / width).pow(power))
                kernel.diagonal(dim1=1, dim2=2).add_(ridge)
                interp = torch.exp(-rate * (radius / width).pow(power))
                alpha = torch.linalg.solve_ex(kernel, residual).result
                values[name] = center.flatten() + (interp[:, None] @ alpha).flatten()
        chunks.append(values)
    return {k: torch.cat([part[k] for part in chunks]) for k in chunks[0]}


# ---- Smooth nonlocal estimates, with bounded solves on overlapping training blocks
def _blocks(x: Tensor, q: Tensor, direction: Tensor, size: int = 1536) -> list[tuple[Tensor, Tensor]]:
    n = len(x)
    if n <= 1.35 * size:
        return [(torch.arange(n, device=x.device), torch.arange(len(q), device=q.device))]
    values, index = (x @ direction).sort(stable=True)
    parts = math.ceil(n / size)
    cuts = torch.arange(1, parts, device=x.device) * n // parts
    routes = torch.searchsorted(values[cuts], q @ direction)
    margin = int(.15 * n / parts)
    return [(index[max(0, i * n // parts - margin):(i + 1) * n // parts + margin], torch.where(routes == i)[0])
            for i in range(parts)]


def _blocked(
    x: Tensor,
    y: Tensor,
    q: Tensor,
    transforms: list[Tensor],
    direction: Tensor,
    work: Counter,
) -> dict[str, Tensor]:
    out = {name: x.new_empty(len(q)) for name in ("gaussian1", "gaussian3", "laplace3")}
    blocks = _blocks(x, q, direction)
    for step in (1, 3):
        a, b = x @ transforms[step - 1], q @ transforms[step - 1]
        width = (a.var(0, correction=0).sum() * 2.).clamp_min(1e-10)
        for train, target in blocks:
            if not len(target):
                continue
            z, t, yt = a[train], b[target], y[train]
            dist, test = _square_dist(z, z) / width, _square_dist(t, z) / width
            center = yt.mean()
            for kind in (["gaussian"] if step == 1 else ["gaussian", "laplace"]):
                if kind == "gaussian":
                    kernel, probe = (-dist).exp(), (-test).exp()
                else:
                    kernel, probe = (-.4 * dist.sqrt()).exp(), (-.4 * test.sqrt()).exp()
                kernel.diagonal().add_(.001)
                lower = torch.linalg.cholesky(kernel)
                alpha = torch.cholesky_solve((yt - center)[:, None], lower).flatten()
                work["triangular"] += 2 * len(train) ** 2
                out[f"{kind}{step}"][target] = center + probe @ alpha
    return out


def local_scores(x: Tensor, y: Tensor, q: Tensor, seed: int, work: Counter) -> dict[str, Tensor]:
    """Read all source rows under both a fixed and a supervised neighborhood distance."""
    if x.size(1) > MAX_DIM:
        # Bound eigendecomposition work even for wide one-hot or fingerprint tables.
        corr = ((x - x.mean(0)).T @ y).abs() / x.std(0, correction=0).clamp_min(1e-6)
        take = corr.argsort(descending=True, stable=True)[:MAX_DIM]
        x, q = x[:, take], q[:, take]
    x, q, y = x.double(), q.double(), y.double()
    out = _nearby(x, y, q, weighted=False)
    transforms, direction = _metrics(x, y, seed, work)
    scale = transforms[1].square().sum(1).clamp_min(1e-5).sqrt()
    fitted = _nearby(x * scale, y, q * scale, weighted=True)
    out.update({f"weighted_{key}": value for key, value in fitted.items()})
    out.update(_blocked(x, y, q, transforms, direction, work))
    return out
