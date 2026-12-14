"""Transfer U statistics directly into the native value space without classifying rows.

    bash scripts/run_rars_lab.sh surface1 12 surface --source GNCEL GN

The leave-one-out option removes the estimator's own diagonal leverage in A.
This property holds for the regression with fixed design and fixed value vectors.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_basis import inject
from _rars_energy import terms
from _rars_lab import View
from _rars_map import support
from _rars_sketch import mapping


# ---- Native responses instead of labels
def value(v: View) -> tuple:
    """Compute the value vectors both with and without the support label increment."""
    first = v.pred.tf_icl.blocks[0]
    w = first.attn.in_proj_weight.chunk(3)[2].float()
    def project(h: Tensor) -> Tensor:
        src = first.norm1(h.float())[0]
        z = F.linear(F.linear(src, w), first.attn.out_proj.weight.float())
        return z - z.mean(0)
    u = project(v.active)
    return u, u - project(v.h[:, :v.k])


def response(t: Tensor, y: Tensor, ridge: float) -> tuple[Tensor, Tensor]:
    """Return ordinary and diagonal-corrected predictions with a free intercept."""
    k = len(y)
    z = t - t[:k].mean(0)
    if min(k, z.shape[1]) > 1536:
        rng = torch.Generator(device=z.device).manual_seed(7123)
        z = z @ torch.randn(z.shape[1], 1024, device=z.device, generator=rng) / 32.
    x = z[:k]
    offset = y.mean(0)
    lam = ridge * x.square().sum() / min(x.shape) + .0001
    if x.shape[1] < k:
        gram = x.T @ x
        gram.diagonal().add_(lam)
        beta = torch.linalg.solve(gram, x.T)
        pred = z @ (beta @ (y - offset))
        leverage = (x * beta.T).sum(1)
    else:
        gram = x @ x.T
        gram.diagonal().add_(lam)
        solve = torch.linalg.inv(gram)
        pred = z @ (x.T @ (solve @ (y - offset)))
        leverage = 1. - lam * solve.diagonal()
    leverage += 1./k
    loo = pred.clone()
    loo[:k] = (pred[:k] - leverage[:, None] * (y - offset)) / (1. - leverage[:, None]).clamp_min(.001)
    return pred, loo


def _surface(v: View, matrix: Tensor, y: Tensor) -> dict:
    out, k = {}, v.k
    code = F.one_hot(y, matrix.shape[1]).float()
    f, label = value(v)
    book = mapping(v, y, matrix.shape[1])["all"]
    targets = torch.cat((f, label, code), -1)
    raw = matrix.flatten(1)
    for reg in (.1, 1., 10.):
        both = response(raw, targets, reg)
        for tag, z in zip(("direct", "loo"), both):
            a, b, p = z.split([f.size(1), f.size(1), code.size(1)], dim=1)
            for key, effect in (("values", a), ("labels", b), ("class", p @ book)):
                with inject(v, effect[None]):
                    out[f"{key}_{tag}_{reg}"] = v.forward()
            if tag == "direct":
                out[f"probe_{reg}"] = (p[k:] + code.mean(0)).clamp_min(1.e-6).log()
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Evaluate direct response compression vs an explicitly class-based write."""
    x, y, q, c, _, _, perm, labels, ids = support(data)
    parts = terms(x, y, q, c, data["meta"]["seed"], set("".join(args.source)))
    out = Counter()
    for name in args.source:
        matrix = torch.cat([parts[i] for i in name], -1)
        for v in vs:
            for rule, pred in _surface(v, matrix, labels[ids]).items():
                if rule.startswith("probe"):
                    out[name + "/" + rule] = pred
                else:
                    out[name + "/" + rule] += pred[:, v.mapping]
    return out
