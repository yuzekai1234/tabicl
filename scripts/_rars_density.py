"""one-vs-rest density evidence from the omitted distribution, A800 only.

    bash scripts/run_rars_lab.sh den1 12 density --source B GB GL GBL GBC GEBC GEBCL GEBCM

Densities, cumulative counts and parametric limits in one calibrated feature family.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_lab import View
from _rars_map import center, distance, evaluate, fold_estimate, local, support
from tabicl._model._anchor_discriminant import ClassMoments
from tabicl._model._anchor_exact import KeyMemory
from tabicl._model._anchor_fold import FoldGeometry


# ---- Conditional class evidence
def _radial(x: Tensor, y: Tensor, target: Tensor, count: int) -> Tensor:
    subset = torch.randperm(len(x), device=x.device, generator=torch.Generator(device=x.device).manual_seed(411))[:24576]
    bank = x[subset]
    hot = F.one_hot(y[subset], count).float()
    pri = (hot.sum(0) + .5) / (len(hot) + .5*count)
    pieces = []
    for q in target.split(512):
        d = distance(q, bank)
        base = d.min(1, keepdim=True).values
        h = (d.mean(1, keepdim=True) - base).clamp_min(.00001)
        terms = []
        for a in (1., 4., 16., 64., 256.):
            mass = ((base - d) * (a / h)).exp() @ hot
            terms.append(center((mass + pri).log()))
        pieces.append(torch.stack(terms, -1))
    return torch.cat(pieces)


def _conditional(src: Tensor, labels: Tensor, dest: Tensor, gaussian: ClassMoments) -> Tensor:
    """Use a single bandwidth expressed in whitened, class-relative units."""
    a, b = [((x.double() - gaussian.center) / gaussian.scale).float() for x in (src, dest)]
    means = gaussian.means.float()
    estimates = []
    d = a.shape[1]
    for j, mu in enumerate(means):
        filt = gaussian.factor[-1, j].float().T
        train = (a[labels == j][:8192] - mu) @ filt
        test = (b - mu) @ filt
        if not len(train):
            train = mu[None] * 0.
        blocks = []
        for q in test.split(1024):
            dist = distance(q, train)
            v = dist.topk(min(16, len(train)), largest=False).values
            stats = []
            for h in (.25, 1., 4.):
                logk = torch.logsumexp(-dist / (2*h), 1) - dist.new_tensor(float(len(train))).log()
                stats.append(logk - .5 * gaussian.logdet[-1, j].float())
            stats.extend([-(v.mean(1) + 1.e-5).log(), -(v[:, 0] + 1.e-5).log()])
            blocks.append(torch.stack(stats, 1))
        estimates.append(torch.cat(blocks))
    return center(center(torch.stack(estimates, 1)).asinh())


def _one_dim(x: Tensor, y: Tensor, dest: Tensor, c: int) -> Tensor:
    """Rank-window mass and equality kernels on the same set of informative coordinates."""
    from tabicl._model._anchor_exact import _screen
    truth = F.one_hot(y, c).float()
    gain = _screen(x, truth)
    take = torch.argsort(gain, descending=True, stable=True)[:min(8, x.shape[1])]
    short = x[:, take].T.contiguous()
    val, ix = torch.sort(short)
    query = dest[:, take].T.contiguous()
    left = torch.searchsorted(val, query)
    right = torch.searchsorted(val, query, right=True)
    counts = F.pad(truth[ix].cumsum(1), (0, 0, 1, 0))
    result = []
    for width in (0, 2, 16, 128):
        bottom = (left - width).clamp_min(0)[..., None].expand(-1, -1, c)
        top = (right + width).clamp_max(len(x))[..., None].expand(-1, -1, c)
        mass = counts.gather(1, top) - counts.gather(1, bottom)
        result.append(center((mass.permute(1, 2, 0) + 1. / c).log()))
    return torch.cat(result, 2)


def family(data: dict, names: list[str]) -> dict:
    """Create complementary restrictions of a class-wise density design without any tree."""
    raw, y, dest, c, x, q, perm, labels, ids = support(data)
    keys = set("".join(names))
    overall = ClassMoments.fit(raw, y, c)
    parts = {"G": overall.read(dest)}
    if "E" in keys:
        parts["E"] = KeyMemory.fit(raw, y, c).read(dest)
    if "B" in keys:
        parts["B"] = _radial(x, y, q, c)
    if "C" in keys:
        parts["C"] = _conditional(raw, y, dest, overall)
    if "L" in keys:
        parts["L"] = _one_dim(raw, y, dest, c)
    if keys & {"M", "N"}:
        geo = FoldGeometry.fit(raw, y, c, data["meta"]["seed"], "none", 16, False)
        metric = geo.calibration
        a = metric.memory.bank
        b = ((metric.mapping.apply(dest).float() - metric.memory.mean) / metric.memory.scale).clamp(-6, 6)
        scale = metric.memory.precision.float().clamp_min(1.e-8).sqrt()
        parts["M"] = local(a*scale, y, b*scale, c)[0]
        parts["N"] = _radial(a*scale, y, b*scale, c)
    if "D" in keys:
        parts["D"] = local(x, y, q, c)[0]
    counts = torch.bincount(y, minlength=c)
    return {name: fold_estimate(torch.cat([parts[s] for s in name], -1), labels, ids, counts, perm) for name in names}


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Analyze posterior evidence without exposing any internal validation labels."""
    return evaluate(args, idx, data, vs, raw, family(data, args.source))
