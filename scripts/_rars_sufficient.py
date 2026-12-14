"""Conditional kernel compression and balancing around a leave-one-out score.

    bash scripts/run_rars_lab.sh select1 8 sufficient --panel half1 --evidence hbank1 --args 0.5

Read the full training population to allocate the same K real slots. The gradient
arms use an analytic leave-one-out ridge score, never the teacher or a query.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_lab import View
from _rars_quota import choose, prior
from _rars_selection_study import exchange, features
from _rars_spread import new_view
from _rars_transport import _axis, _codes


# ---- Finite-support mean and gradient discrepancies
def maps(x: Tensor, seed: int, width: int = 128) -> dict:
    """Comparable smooth, marginal and joint feature maps."""
    d = x.shape[1]
    z = ((x-x.mean(0))/x.std(0).clamp_min(.01)).clamp(-3., 3.)/d**.5
    rank = _axis(x)
    count = _codes(x, seed, width)*width**.5
    kernel = features(z, seed, "locked", width)
    order = features(rank, seed, "locked", width)
    cyclic = features(torch.cat((z, rank), 1)/2.**.5, seed, "locked", width)
    combined = torch.cat((kernel, count), 1)
    return dict(base=kernel, rank=order, joint=cyclic, marginal=count, both=combined,
                smooth=torch.cat((kernel, order), 1),
                product=torch.cat((kernel, count, count*kernel[:, :width]), 1))


def gradient(x: Tensor, y: Tensor, c: int, seed: int) -> dict:
    """A low-rank sketch of the leave-one-out label residual times feature covariance."""
    hot = F.one_hot(y, c).float()
    z = x - x.mean(0)
    target = hot-hot.mean(0)
    g = z.T @ z
    g.diagonal().add_(g.diagonal().mean().clamp_min(.01)*.1)
    projection = torch.linalg.solve(g, z.T).T
    leverage = ((z*projection).sum(1) + 1./len(x)).clamp(0., .99)
    residual = (target - z @ (projection.T @ target))/(1.-leverage[:, None])
    rng = torch.Generator(device=x.device).manual_seed(seed+323)
    signs = torch.randn(c, x.size(1), generator=rng, device=x.device)
    raw = (residual @ signs)*x
    def norm(m: Tensor) -> Tensor:
        return m*(z.norm()/m.norm().clamp_min(.001))
    grad = norm(raw)
    error = residual.norm(dim=1, keepdim=True)
    return dict(gradient=grad, gradmean=torch.cat((z, grad), 1),
                confidence=norm((1.2-error.clamp(0., 1.))*z),
                residual=norm(z*error), emphasis=torch.cat((z, norm(z*error)), 1))


def policies(data: dict, seed: int, base: Tensor) -> dict:
    """Use identical random pair proposals and compare only the effect of the initial kernel."""
    x, y = data["x"], data["labels"]
    mapped = maps(x, seed)
    mapped.update(gradient(mapped["both"], y, data["meta"]["c"], seed))
    return {name: exchange(feature, y, base, seed, 6) for name, feature in mapped.items()}


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Measure the prior-corrected raw model; an evidence cache cannot be reused across active sets."""
    x, y, seed = data["x"], data["labels"], data["meta"]["seed"]
    result = Counter()
    base = choose(y, len(data["ids"]), seed, float(args.args[0]))
    for key, ids in policies(data, seed, base).items():
        xk = torch.cat((x[ids], data["query"]))
        for old in vs:
            v = new_view(model, old, xk, old.mapping, ids, y)
            result[key] += (v.forward() + prior(v.y, ids, v.c))[:, v.mapping]
    return result
