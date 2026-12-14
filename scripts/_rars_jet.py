"""Do rows with the same calibrated posterior hide different local decision geometry?

    bash scripts/run_rars_lab.sh jet1 4 jet --panel bins1 --evidence bbank1 \
        --source GNCELB --args branch1.last+E

For the very kernel used to produce evidence, write a sketch of its Jacobian
and of the learned input metric. The derivative is of the analytic statistical
read only. No frozen-model gradients, extra forward pass or new model fit.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_accum import _boxes
from _rars_energy import terms
from _rars_joint_fit import solve
from _rars_kernel import Field, axis, dist
from _rars_lab import View
from _rars_law import evidence, separate
from _rars_map import center, support
from _rars_orbit import design
from _rars_probe import inputs
from _rars_quota import prior
from _rars_unpool import rescale


# ---- A low-rank sketch of a per-example Jacobian
def derivative(model: Field, query: Tensor, limit: int = 8) -> Tensor:
    """Record derivatives along 64 directions in up to eight response coordinates."""
    gen = torch.Generator(device=query.device).manual_seed(802)
    d, c = query.size(1), model.coefficient.size(1)
    directions = torch.randn(d, 64, device=query.device, generator=gen)/8.
    if c > limit:
        code = torch.randn(c, limit, device=query.device, generator=gen)/limit**.5
        coef = model.coefficient @ code
    else:
        coef = model.coefficient
    summary = model.basis @ directions
    values = []
    for u in query.split(256):
        x = u @ directions
        radius = dist(u, model.basis)
        slopes = ((-radius).exp()/radius.clamp_min(.001)).masked_fill(radius<.001, 0.)
        weights = slopes[None]*coef.T[:, None, :]
        contrast = weights @ summary-weights.sum(-1, keepdim=True)*x
        values.append(contrast.transpose(0, 1).flatten(1))
    return torch.cat(values)


def hidden(x: Tensor, y: Tensor, q: Tensor, c: int) -> tuple:
    """Compute sketched derivatives using the kernel path already charged to the late posterior."""
    a, b = design(x, q, "mixed")
    use = torch.randperm(len(x), generator=torch.Generator(device=x.device).manual_seed(815), device=x.device)[:3072]
    truth = F.one_hot(y[use], c).float()
    metric = x.new_ones(a.size(1))
    scores = []
    for j in range(3):
        field = Field.fit(a[use], truth, metric)
        z = field.apply(b)
        scores.append(center(torch.stack((z, (z.clamp_min(0)+.01/c).log(), 2.*torch.asinh(8.*(z-field.mean))), 2)))
        if j < 2:
            metric = axis(field.agop(a[use]), False, .25)
    adaptive = field.map(b, metric)
    jac = derivative(field, adaptive)
    return torch.cat(scores, 2), dict(raw=b, metric=adaptive, gradient=jac, direction=F.normalize(jac, dim=1))


def frame(t: Tensor, h: Tensor, ref: Tensor, order: Tensor, seed: int) -> tuple[Tensor, Tensor]:
    """Match the common score magnitude on support, optionally using directions aligned with the frozen states."""
    k, d = h.shape
    rng = torch.Generator(device=t.device).manual_seed(seed)
    t = t-t[:k].mean(0)
    h = h-h.mean(0)
    if t.size(1) > d:
        t = t @ (torch.randn(t.size(1), d, device=t.device, generator=rng)/d**.5)
    stable = t @ (torch.randn(t.size(1), d, device=t.device, generator=rng)/d**.5)
    corr = t[:k].T @ h
    # A regularized partial isometry for projecting features to row space.
    u, s, v = torch.linalg.svd(corr, full_matrices=False)
    aligned = t @ ((u*(s/(s+s.mean()*.1+.00001))) @ v)
    def resize(x: Tensor) -> Tensor:
        return rescale(x, ref, order)
    return resize(stable), resize(aligned)


# ---- Geometry and content controls
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Treatment, random direction and reverse alignments share the same shallow read."""
    x, u, q, c, _, _, order, y, ids = support(data)
    bank = inputs(args, idx, data)
    stats = terms(x, u, q, c, data["meta"]["seed"], set(args.source[0]))
    stats.update(_boxes(x, u, q, c))
    score, fields = hidden(x, u, q, c)
    tree = evidence(args.args[0], args, idx, data, bank, vs[0])
    obs = [stats[label] for label in args.source[0]]+[score]
    z, parts = solve(obs, y[ids], torch.bincount(u, minlength=c), order, tree, .5, 4., 0.)
    p = (z-prior(y, ids, c)).softmax(1)
    pred, adj = Counter(), 0.
    for v in vs:
        adj = adj+prior(v.y, ids, v.c)[v.mapping]
        mean, res, _, base, ref = separate(v, y[ids], p, parts, order)
        main = .25*(mean+res)
        pred["plain"] += v.forward(main[None])[:, v.mapping]
        for label, measure in fields.items():
            r, aligned = frame(measure, v.h[0, :v.k].float(), ref, order, 123)
            for tag, delta in (("iso", r*.25), ("strong", r*.5), ("align", aligned*.25),
                               ("reverse", -aligned*.25), ("only", .25*(r-res))):
                pred[label+"/"+tag] += v.forward((main+delta)[None])[:, v.mapping]
    out = {}
    for name, logits in {"off": raw, **pred}.items():
        for w in (0, 50, 60):
            out[f"{w}/"+name] = (logits+adj).lerp(z[len(ids):], .01*w)
    return out
