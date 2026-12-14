"""Estimate one set of coefficients for visible-receiver and omitted-receiver populations.

    bash scripts/run_rars_lab.sh integral1 4 integral --panel bins1 --evidence bbank1 \
        --source GNCELBR --args population1 cat both

The class ratio controls the target label frequency in the fit only. A and U
have unequal sample counts and different measurement fidelity. Assess the two
domains with explicit total weights, while keeping the inference rule fixed.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_cycle import predict
from _rars_expert import _newton
from _rars_families import compare, heads
from _rars_lab import View
from _rars_latin import encoding
from _rars_map import center
from _rars_population import context, select


# ---- Population measure
def normalize(
    train: list[Tensor], test: list[Tensor], total: Tensor,
) -> tuple[Tensor, Tensor, Tensor, list[int]]:
    """Fit one marginal scale per measurement, including the prior in a separate coordinate."""
    bias = center((total.float()+1).log()[None])[0]
    widths = [t.size(2) for t in train]
    axes = torch.cat([bias.new_full((d,), d**.5) for d in widths[:-1]])
    scores = torch.cat(train[:-1], 2)
    loc = scores.mean(0)
    sd = scores.var(0).mean(0).sqrt().clamp_min(.1)*axes
    u = torch.cat(((scores-loc)/sd, train[-1]-bias[:, None]), 2)
    v = torch.cat(((torch.cat(test[:-1], 2)-loc)/sd, test[-1]-bias[:, None]), 2)
    return u, v, bias, widths


def fits(
    visible: list[Tensor],
    omitted: list[Tensor],
    test: list[Tensor],
    target: Tensor,
    unselected: Tensor,
    total: Tensor,
    shared: bool,
) -> dict:
    """Separate feature normalization from class-weighted regression."""
    c = len(total)
    if shared:
        data = [torch.cat(pair) for pair in zip(visible, omitted)]
        train, q, bias, widths = normalize(data, test, total)
    else:
        a, q, bias, widths = normalize(visible, test, total)
        b, _, _, _ = normalize(omitted, test, total)
        train = torch.cat((a, b))
    y = torch.cat((target, unselected))
    classes = torch.eye(c, device=y.device)-1./c
    x = torch.cat((classes.expand(len(y), -1, -1), train), 2)
    out = {}
    config = (("equal", .5, 4.), ("prior", .25, 4.), ("anchor", .75, 4.), ("shrink", .5, 16.))

    def frequency(obs: Tensor) -> Tensor:
        weights = (total/torch.bincount(obs, minlength=c).clamp_min(1))[obs]
        return weights/weights.sum()

    m, n = frequency(target), frequency(unselected)
    for name, a, ridge in config:
        weights = torch.cat((a*m, (1.-a)*n))*len(y)
        w = _newton(x, y, bias.expand(len(y), -1), weights, ridge)
        factors = torch.stack([s.sum(2) for s in (q*w[c:]).split(widths, 2)], 2)
        z = center(bias+classes @ w[:c]+factors.sum(2))
        out[name] = z, factors
    return out


# ---- Only the receiver domain changes, never the final decoder
def joint(a: list, b: list, n: list, y: Tensor, u: Tensor, order: Tensor, shared: bool) -> dict:
    """Estimate all support signals out of fold. Q is scored by U, N or their equal measure."""
    k, c = len(y), a[0].size(1)
    train = torch.bincount(u, minlength=c)
    one, two = order.tensor_split(2)
    results = {}
    for source, recv in ((one, two), (two, one), (order, None)):
        pop = train + torch.bincount(y[source], minlength=c)*(k/len(source))
        if recv is None:
            probe = [torch.cat((v[k:], w)) for v, w in zip(a, n)]
        else:
            probe = [v[recv] for v in a]
        options = fits([v[source] for v in a], b, probe, y[source], u, pop, shared)
        for key, fields in options.items():
            if recv is not None:
                if key not in results:
                    results[key] = [v.new_empty((k, *v.shape[1:])) for v in fields]
                for buf, values in zip(results[key], fields):
                    buf[recv] = values
                continue
            old, new = zip(*(v.chunk(2) for v in fields))
            for mode in ("updated", "first", "both", "full"):
                updated = []
                for prefix, v, w in zip(results[key], old, new):
                    query = v if mode == "first" else w if mode == "full" else (v+w)*.5
                    if mode == "updated":
                        # Only refresh the tree term in full. z and terms agree by construction.
                        diff = new[1][..., -1]-old[1][..., -1]
                        if query.ndim==2:
                            query = center(query+.5*diff)
                        else:
                            query[..., -1] = w[..., -1]
                    updated.append(torch.cat((prefix, query)))
                results[key+"_"+mode] = updated
    return {tag: val for tag, val in results.items() if "_" in tag}


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Benchmark population-weighted calibration against the two separate fits on identical observations."""
    u, y, order, a, b, n = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs)>1:
        vs = encoding(vs, data, model, raw, "sparse")
    baseline = heads(vs, ids)
    out = {}
    for name in args.source:
        for tree in args.args[1:]:
            groups = select(a, b, n, name, tree)
            results = {"average": predict(y, u, order, *groups)["average"]}
            for shared in (False, True):
                for key, val in joint(*groups, y, u, order, shared).items():
                    if not key.startswith("equal_") and not key.endswith("updated"):
                        continue
                    results[("unified_" if shared else "separate_")+key] = val
            for fit, (z, parts) in results.items():
                for tag, score in compare(vs, labels, ids, z, parts, order, baseline).items():
                    out[f"{name}_{tree}_{fit}/"+tag] = score
    return out
