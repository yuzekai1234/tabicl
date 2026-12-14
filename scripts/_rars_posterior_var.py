"""Training-data Laplace approximation to uncertainty of the conditional logit.

Development only via study_rars_scope.py with the laplace option. The Hessian
is evaluated at the original solution. No query outcomes enter the estimate
or the reliability adjustment.
"""

from __future__ import annotations

from math import pi
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

import _rars_value_fit as model
from _rars_evidence_transform import regularize
from _rars_lab import View
from study_rars_scope import heads


def _adjusted(
    vs: list[View], logits: list[Tensor], base: Tensor, alpha: Tensor | float,
) -> Tensor:
    if len(vs) == 1:
        return logits[0][:, vs[0].mapping].lerp(base, alpha)
    q = base.log_softmax(1)
    native = [s.log_softmax(1) for s in logits]
    for _ in range(12):
        p = q.softmax(1)
        step = sum((s - v.project(p).clamp_min(1.e-15).log())[:, v.mapping] for v, s in zip(vs, native))
        q = (q + (alpha * (base-q) + (1.-alpha) * step) / (alpha + (1.-alpha)*len(vs))).log_softmax(1)
    return q


def _moments(features: Tensor, z: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
    c = z.size(1)
    eye = torch.eye(c, device=z.device)
    inv = torch.linalg.inv_ex(h).inverse
    s, v = [], []
    for x, t in zip(features.split(256), z.split(256), strict=True):
        field = torch.cat((eye.expand(len(x), -1, -1), x), 2)
        m = (t.softmax(1).unsqueeze(-1) * field).sum(1, keepdim=True)
        a = field - field.mean(1, keepdim=True)
        b = field - m
        s.append(((a @ inv) * a).sum((1, 2))[:, None] * (2. / (c - 1)))
        v.append(((b @ inv) * b).sum(2))
    return torch.cat(s).clamp_min(0.), torch.cat(v).clamp_min(0.)


def laplace(
    vs: list[View], labels: Tensor, ids: Tensor, u: Tensor, order: Tensor, design: tuple,
) -> dict:
    """Integrate curvature in the marginal prediction or discount the final odds."""
    groups = [regularize(d, "base_root") for d in design]
    k, c = len(ids), groups[0][0].size(1)
    solve = model._newton
    hessian = []

    def capture(x: Tensor, y: Tensor, w: Tensor, bias: Tensor, penalty: float) -> Tensor:
        a = solve(x, y, w, bias, penalty)
        if len(y) == len(labels):
            _, h = model._derivatives(x, F.one_hot(y, c).float(), w, bias + a[:c], a[c:])
            h.diagonal().add_(penalty)
            hessian.append((h, bias))
        return a

    with patch.object(model, "_newton", capture):
        read = model.pooled(labels[ids], u, order, *groups)
    (h, bias), = hessian
    score = read.logits[k:]
    active, other, whole = groups
    widths = [a.size(2) for a in active[:-1]]
    scale = torch.cat([bias.new_full((w,), w**.5) for w in widths])
    x = torch.cat([torch.cat((a[order], b)) for a, b in zip(active[:-1], other[:-1])], 2)
    q = torch.cat([.5 * (a[k:]+b) for a, b in zip(active[:-1], whole[:-1])], 2)
    t = (q-x.mean(0)) / (scale * x.var(0).mean(0).sqrt().clamp_min(.1))
    tree = .5 * (active[-1][k:]+whole[-1])-bias[:, None]
    s, v = _moments(torch.cat((t, tree), 2), score, h)
    ans = {}
    for name, item in (("on", read), ("off", None)):
        states = heads(vs, labels, ids, order, item)
        ans[f"60/base_{name}"] = _adjusted(vs, states, score, .60)
        for suffix, level in (("full", 1.), ("half", .5), ("weak", .25)):
            slope = (1. + level * pi/8. * s).rsqrt()
            temp = _adjusted(vs, states, score * slope, .60)
            w = .60 / (.60 + .40 / slope.square())
            ans[f"60/sky_{suffix}_{name}"] = temp
            ans[f"60/weight_{suffix}_{name}"] = _adjusted(vs, states, score, w)
            ans[f"60/moment_{suffix}_{name}"] = _adjusted(vs, states, score + .5*level*v, .60)
            ans[f"60/smooth_{suffix}_{name}"] = _adjusted(vs, states, score + .5*level*v/(1.+s), .60)
    return ans
