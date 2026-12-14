"""Balance real supports in coordinates contributed to native column inducers.

    bash scripts/run_rars_lab.sh balancecol1 4 influence --panel panel01 --args 0.5

Approximate the derivative of a self-normalized first column attention statistic
with random linear projections. Proposals and quotas are common across arms.
Include nonlinear neighborhoods and a purely empirical marginal control.
"""

from __future__ import annotations

import argparse
from collections import Counter

import torch
from torch import Tensor
from torch.nn import functional as F

from _rars_induce import _dictionary
from _rars_lab import View
from _rars_quota import choose, prior
from _rars_selection_study import exchange
from _rars_spread import new_view
from _rars_transport import _axis, _codes


# ---- Scores before the first support-to-inducer operation
def native(
    col: torch.nn.Module, x: Tensor, v: View, base: Tensor, seed: int, size: int = 32, width: int = 256,
) -> tuple[Tensor, Tensor]:
    """Sketch influence on first-layer values without emitting column tokens for U."""
    generator = torch.Generator(device=x.device).manual_seed(seed+943)
    y, k, c = v.y.long(), len(base), v.c
    groups = col.feature_grouping(x[None])[0].transpose(0, 1).float()
    gram, eps, score, value, bias = _dictionary(col, c, k)
    n, d = len(x), len(groups)
    heads, count, r = score.shape
    index = torch.randint(heads*count, (d, size), device=x.device, generator=generator)
    queries = score.flatten(0, 1)[index]
    direction = torch.randn((d, size, value.size(-1)), generator=generator, device=x.device)
    columns = (value[index//count]*direction[..., None, :]).sum(-1)
    columns = columns/columns.norm(dim=-1, keepdim=True).clamp_min(.001)
    yhot = F.one_hot(y, c).float()
    weight = torch.bincount(y[base], minlength=c).float()/torch.bincount(y, minlength=c).clamp_min(1)
    total = x.new_zeros(n, width)
    robust = torch.zeros_like(total)
    batch = max(1, 2**21//(size*n))
    for start in range(0, d, batch):
        ids = slice(start, min(d, start+batch))
        raw = groups[ids]
        z = torch.cat((raw, yhot.expand(len(raw), -1, -1)), 2)
        z = z*((z @ gram*z).sum(2, keepdim=True)+eps).clamp_min(eps).rsqrt()
        logits = z @ queries[ids].transpose(1, 2)
        strength = (logits-logits.amax(1, keepdim=True)).exp()
        mass = strength*weight[y, None]
        norm = mass.sum(1, keepdim=True).clamp_min(1.e-10)
        value_term = z @ columns[ids].transpose(1, 2)
        target = (mass*value_term).sum(1, keepdim=True)/norm
        contribution = (strength*k/norm)*(value_term-target)
        projection = torch.randn(len(raw)*size, width, device=x.device, generator=generator)
        def sketch(w: Tensor) -> Tensor:
            return w.transpose(0, 1).flatten(1) @ projection
        total += sketch(contribution)
        rms = contribution.square().mean(1, keepdim=True).sqrt().clamp_min(1.e-5)
        robust += sketch((contribution/rms).clamp(-4., 4.))
    return total, robust


def _unit(x: Tensor) -> Tensor:
    y = x-x.mean(0)
    return y*(len(x)**.5/y.norm().clamp_min(.001))


def variants(model, x: Tensor, vs: list[View], base: Tensor, seed: int) -> dict:
    """Use the frozen column prior, the raw marginal scores, and their second moments."""
    pair = [native(model.col_embedder, x, v, base, seed+j) for j, v in enumerate(vs)]
    a, b = [_unit(torch.cat(values, 1)) for values in zip(*pair)]
    z = _unit(_codes(x, seed, 256))
    rank = _unit(_axis(x))
    def product(v: Tensor) -> Tensor:
        shifted = v.roll(v.size(1)//3, dims=1)
        return torch.cat((v, _unit(shifted*v)), 1)
    return dict(native=a, robust=b, quadratic=product(b), bins=product(z),
                both=torch.cat((b, z), 1), rank=torch.cat((rank, b), 1),
                joint=torch.cat((b, z, _unit(b[:, :z.size(1)]*z)), 1))


# ---- First isolate the real row exchange
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Recompute the column, row and ICL encoders once per candidate."""
    x, y, seed = data["x"], data["labels"], data["meta"]["seed"]
    base = choose(y, len(data["ids"]), seed, float(args.args[0]))
    out = Counter()
    for tag, feature in variants(model, x, vs, base, seed).items():
        ids = exchange(feature, y, base, seed, 6)
        sample = torch.cat((x[ids], data["query"]))
        for old in vs:
            v = new_view(model, old, sample, old.mapping, ids, y)
            out[tag] += (v.forward()+prior(v.y, ids, v.c))[:, v.mapping]
    return out
