"""Single, class-symmetric readout for the omitted support.

    bash scripts/run_rars_lab.sh map1 12 map --source G D GD GE GDE GDT GDET

A development ablation specified by letters. G is Gaussian class log density,
D is local mass, E is equality, T uses the previous shallow trees and K is
a kernel solve. Some arms intentionally charge multiple families for controls.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_concept import baseline
from _rars_kernel import Field
from _rars_lab import RUNS, View
from tabicl._model._anchor_discriminant import ClassMoments
from tabicl._model._anchor_exact import KeyMemory
from tabicl._model._anchor_fold import FoldReadout


# ---- A shared support split and a one-parameter-per-feature calibration
def fold_estimate(terms: Tensor, y: Tensor, ids: Tensor, counts: Tensor, perm: Tensor, penalty: float = 24.) -> Tensor:
    """Fit on the opposite half only for every anchor. Use all anchors for new queries."""
    k = len(ids)
    left, right = perm.tensor_split(2)
    z = terms.new_empty(terms.shape[:2])
    for fit, held in ((left, right), (right, left), (torch.arange(k, device=y.device), slice(k, None))):
        head = FoldReadout.fit(terms[fit], y[ids[fit]], counts, k, penalty)
        z[held] = head.apply(terms[held])
    return z


def center(z: Tensor) -> Tensor:
    """Drop the common per-observation term."""
    return z - z.mean(1, keepdim=True)


def distance(x: Tensor, basis: Tensor) -> Tensor:
    """Clipped squared distance in the supplied feature space."""
    return (x.square().sum(1, keepdim=True) + basis.square().sum(1) - 2 * (x @ basis.T)).clamp_min(0)


def local(x: Tensor, y: Tensor, target: Tensor, c: int, cap: int = 32768) -> tuple[Tensor, Tensor]:
    """Density contrasts from the same nested neighborhoods, with and without local radius."""
    order = torch.randperm(len(x), device=x.device, generator=torch.Generator(device=x.device).manual_seed(411))[:cap]
    src, labels = x[order], y[order]
    masses, radial = [], []
    for part in target.split(1024):
        d = distance(part, src)
        val, idx = d.topk(64, largest=False)
        classes = labels[idx]
        unit = torch.ones_like(val)
        out = []
        for size in (1, 4, 16, 64):
            count = part.new_zeros((len(part), c)).scatter_add_(1, classes[:, :size], unit[:, :size])
            out.append(center((count + 1./c).log()))
        masses.append(torch.stack(out, dim=2))
        rad = []
        for bw in (1, 8, 64):
            weights = (-val / val[:, bw-1:bw].clamp_min(.00001)).exp()
            votes = part.new_zeros((len(part), c)).scatter_add_(1, classes, weights)
            rad.append(center((votes + 1./c).log()))
        exact = part.new_zeros((len(part), c)).scatter_add_(1, classes, (val <= .000001).float())
        rad.append(center((exact + 1./c).log()))
        radial.append(torch.stack(rad, dim=2))
    return torch.cat(masses), torch.cat(radial)


def support(data: dict) -> tuple:
    """Separate A from its complement without exposing any A labels to the field."""
    x, y, q, ids = (data[key] for key in ("x", "labels", "query", "ids"))
    c = data["meta"]["c"]
    mask = torch.ones(len(x), dtype=torch.bool, device=x.device)
    mask[ids] = False
    raw = x[mask].float()
    target = torch.cat((x[ids], q)).float()
    a, scale = raw.mean(0), raw.std(0).clamp_min(.0001)
    u, t = [((z - a) / scale).clamp(-4, 4) / x.shape[1]**.5 for z in (raw, target)]
    perm = torch.randperm(len(ids), device=x.device,
                          generator=torch.Generator(device=x.device).manual_seed(data["meta"]["seed"] + 143))
    return raw, y[mask], target, c, u, t, perm, y, ids


def _profiles(data: dict, args: argparse.Namespace) -> dict[str, Tensor]:
    raw, labels, target, c, a, b, perm, y, ids = support(data)
    hot = torch.nn.functional.one_hot(labels, c).float()
    counts = torch.bincount(labels, minlength=c)
    keys = set("".join(args.source))
    parts = {}
    if "G" in keys:
        parts["G"] = ClassMoments.fit(raw, labels, c).read(target)
    if "E" in keys:
        parts["E"] = KeyMemory.fit(raw, labels, c).read(target)
    if keys & {"D", "R"}:
        parts["D"], parts["R"] = local(a, labels, b, c)
    if "W" in keys:
        cov = a.T @ a
        cov.diagonal().add_(.1 * cov.diagonal().mean())
        factor = torch.linalg.inv(torch.linalg.cholesky(cov)).T
        parts["W"] = local(a @ factor, labels, b @ factor, c)[0]
    if "K" in keys:
        fit = Field.fit(a, hot, torch.ones(a.shape[1], device=a.device))
        p = fit.apply(b)
        parts["K"] = torch.stack([4*center(p), center((p.clamp_min(0) + .02 / c).log())], -1)
    if "T" in keys:
        from _rars_probe import inputs
        bank = inputs(args, data["id"], data)
        parts["T"] = center(bank["u"][:, :, :1])
    if "S" in keys:
        from _rars_probe import inputs
        bank = inputs(args, data["id"], data)
        parts["S"] = center(bank["u"][:, :, 1:2])
    out = {}
    for name in args.source:
        terms = torch.cat([parts[s] for s in name], -1)
        out[name] = fold_estimate(terms, y, ids, counts, perm)
    return out


# ---- Shared paired readout vs representation experiment
def evaluate(args: argparse.Namespace, idx: int, data: dict, vs: list[View], raw: Tensor, archive: dict) -> dict:
    """Store each internal source only once for studies of its downstream effects."""
    torch.save(dict(**archive, key=data["meta"]["key"], assigned=data["meta"]["assigned"]), RUNS / args.name / f"{idx}.pt")
    out = {}
    for source, z in archive.items():
        for name, value in baseline(vs, z, data["labels"][data["ids"]], raw, "detail").items():
            out[source + "/" + name] = value
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Assess the same validation targets, without scoring missing or failed sources as zeros."""
    return evaluate(args, idx, data, vs, raw, _profiles(dict(data, id=idx), args))
