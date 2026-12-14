"""One class-conditional kernel for ordered and low-cardinality axes. Internal splits only.

    RARS_LAB=study_rars_partition bash scripts/run_rars_lab.sh partition1 4 partition \
        --panel bins1 --args population1 shells1 --source J+H:cat GC+NV+EBH+J:cat GC+NV+EBH+R:cat

Read a common axis partition at three intensities. J is the supervised
kernel response, Z the unweighted control, P local mass on the same metric.
No decision about the official evaluation depends on these experiments.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor
from torch.nn import functional as F

import _rars_lab as lab
import _rars_probe as probe
from _rars_families import compare, heads
from _rars_lab import RUNS, View
from _rars_latin import encoding
from _rars_map import center, support
from _rars_population import context, load_checked
from study_rars_omission import augment, fit
from tabicl._model._anchor_metric import SupportMap


# ---- Integrate the reduction in class impurity over all ordered cuts, correcting ties
def intensity(x: Tensor, hot: Tensor) -> Tensor:
    """Ratio of integrated squared bridge to its conditional random-permutation mean."""
    n = len(x)
    if n < 2:
        raise ValueError("Two rows required")
    piece = max(1, (2**21) // hot.numel())
    residual = hot - hot.mean(0)
    dispersion = residual.square().sum() / n
    r = torch.arange(1, n, device=x.device, dtype=x.dtype)
    expected = (r * (n-r) / (n-1)) * dispersion
    output = []
    for z in x.T.contiguous().split(piece):
        v, which = z.sort(dim=1)
        width = v.diff(dim=1)
        value = residual[which].cumsum(1)[:, :-1].square().sum(2)
        score = (width * value).sum(1)
        null = (width * expected).sum(1)
        output.append(score / null.clamp_min(.00001))
    return torch.cat(output)


def _class_scores(pred: Tensor, base: Tensor) -> Tensor:
    c = pred.size(1)
    return center(torch.stack((pred, (pred.clamp_min(0) + .01/c).log(), 2.*torch.asinh(8.*(pred-base))), 2))


def profile(a: Tensor, b: Tensor, y: Tensor, weight: Tensor, moments: bool) -> tuple[Tensor, Tensor | None]:
    """Use a single distance matrix, sharing all basis rows and membership tests."""
    a = a * weight
    b = b * weight
    gram = torch.cdist(a, a, p=1)
    avg = gram.mean().clamp_min(.00001)
    gram = gram / avg
    center_y = y.mean(0)
    target = y - center_y
    coefficients = []
    for rate, reg in ((.25, .01), (2., .02), (8., .01)):
        kernel = (-gram * rate).exp()
        kernel.diagonal().add_(reg)
        coefficients.append((rate, torch.linalg.solve(kernel, target)))
    result, local = [], []
    base = (y.sum(0) + 1.) / (len(y)+y.size(1))
    for chunk in b.split(2048):
        d = torch.cdist(chunk, a, p=1) / avg
        vals = [_class_scores((-d * rate).exp() @ coef + center_y, center_y) for rate, coef in coefficients]
        result.append(torch.cat(vals, 2))
        if moments:
            delta = d.amin(1, keepdim=True) - d
            mass = [((delta * t).exp() @ y + base).log() for t in (4., 16., 64., 256.)]
            local.append(center(torch.stack(mass, 2)))
    return torch.cat(result), torch.cat(local) if moments else None


def extract(x: Tensor, y: Tensor, query: Tensor, c: int) -> dict:
    """Axis weights see the full permitted support, not the query distribution or any query outcome."""
    mapping = SupportMap.fit(x, "mixed")
    train = mapping.apply(x)
    receivers = mapping.apply(query)
    hot = F.one_hot(y, c).float()
    beta = intensity(train, hot)
    gen = torch.Generator(device=x.device).manual_seed(531)
    ids = torch.randperm(len(train), device=x.device, generator=gen)[:2048]
    active, targets = train[ids], hot[ids]
    fixed, _ = profile(active, receivers, targets, torch.ones_like(beta), False)
    kernel, mass = profile(active, receivers, targets, (1. + beta).sqrt(), True)
    heavy, _ = profile(active, receivers, targets, 1. + beta, False)
    return dict(Z=fixed, J=kernel, P=mass, W=heavy)


# ---- Three-fold estimates within U, using the same folds as the official estimator
def observations(data: dict) -> tuple[dict, dict, dict]:
    """Keep all A observations independent of active labels given the ordered choice."""
    x, u, q, c, _, _, _, y, ids = support(data)
    a = extract(x, u, q, c)
    whole = extract(data["x"], y, q[len(ids):], c)
    gen = torch.Generator(device=x.device).manual_seed(data["meta"]["seed"] + 707)
    folds = torch.randperm(len(x), generator=gen, device=x.device).tensor_split(3)
    b = {key: w.new_empty(len(x), c, w.size(2)) for key, w in a.items()}
    for j, dst in enumerate(folds):
        tr = torch.cat([r for i, r in enumerate(folds) if i != j])
        for key, value in extract(x[tr], u[tr], x[dst], c).items():
            b[key][dst] = value
    return a, b, whole


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare against rank, tree and kernel variants using the same decoder and seeds."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    augment(data, idx, args.name, args.args[1], parts)
    if len(args.args) > 2:
        extra = load_checked(args.args[2], data, idx)["partition"]
    else:
        extra = observations(data)
        torch.save(dict(partition=extra, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
                   RUNS / args.name / f"{idx}.pt")
    for current, observed in zip(parts, extra):
        current.update(observed)
    base = heads(vs, ids)
    results = {}
    for source in args.source:
        z, m = fit(parts, source, y, u, order)
        for key, score in compare(vs, labels, ids, z, m, order, base).items():
            results[source + "/" + key] = score
    return results


if __name__ == "__main__":
    probe.STUDIES.update(partition="study_rars_partition")
    lab.main()
