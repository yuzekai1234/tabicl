"""A common class-space geometry without a learned label dictionary. Internal study only.

    RARS_LAB=study_rars_frame bash scripts/run_rars_lab.sh frame1 4 frame \
        --panel bins1 --args population1 shells1 --source GC+NV+EBH+R:cat

For C classes and G contributions map a C, C*G or C*(1+G) vector into
nonconstant Walsh rows in the native feature dimension. For d inputs or
more, concatenate distinct bases. Norms use only support measurements.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from typing import Iterator

import torch
from torch import Tensor
from torch.nn import functional as F

import _rars_lab as lab
import _rars_probe as probe
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import separate
from _rars_population import context
from _rars_quota import prior
from _rars_unpool import rescale
from study_rars_omission import augment, fit


# ---- Reference population and fixed isometries
@lru_cache(maxsize=64)
def walsh(d: int, h: int, device: torch.device, seed: int) -> Tensor:
    """Map coordinates to zero-mean, unit-norm balanced sign patterns."""
    if d < 1 or h < 2 or (h & (h - 1)):
        raise ValueError("Expected positive input width and power-of-two hidden dimension")
    gen = torch.Generator(device=device).manual_seed(seed)
    blocks = []
    remaining = d
    while remaining > 0:
        width = min(h-1, remaining)
        row = 1 + torch.randperm(h-1, generator=gen, device=device)[:width]
        col = torch.randperm(h, generator=gen, device=device)
        codes = row[:, None] & col
        step = 1
        while step < h.bit_length():
            codes = codes ^ (codes >> step)
            step *= 2
        blocks.append((1.-2.*(codes & 1))/h**.5)
        remaining -= width
    return torch.cat(blocks)


def _center(x: Tensor) -> Tensor:
    return x - x.mean(1, keepdim=True)


def _copula(x: Tensor, order: Tensor) -> Tensor:
    """Use only per-fold support ranks. Repeated training rows share their mid-rank."""
    k = len(order)
    out = torch.empty_like(x)
    for rows, dest in [(i, i) for i in order.tensor_split(2)] + [(order, slice(k, None))]:
        population = x[rows].T.contiguous().sort(1).values
        key = x[dest].T.contiguous()
        a = torch.searchsorted(population, key)
        b = torch.searchsorted(population, key, right=True)
        z = (a + b - len(rows)).to(x.dtype) / (len(rows)+1.)
        out[dest] = (2.**.5 * torch.erfinv(z)).T
    return out


def inputs(p: Tensor, m: Tensor, y: Tensor, order: Tensor) -> tuple:
    """Build joint fields once, before applying any class code."""
    pi = F.one_hot(y, p.size(1)).float().mean(0)
    probability = p - pi
    log = _center(p.clamp_min(.0001).log() - pi.clamp_min(.0001).log())
    scores = _center(m)
    residual = (scores-scores.mean(2, keepdim=True)).flatten(1)
    return probability, log, residual, scores.flatten(1)


def paired(z: Tensor, m: Tensor, norm: Tensor, order: Tensor) -> Tensor:
    """Give the consensus and the complementary channels equal energy."""
    return torch.cat((rescale(z, norm, order), rescale(m, norm, order)), 1)


def _norm(x: Tensor) -> Tensor:
    return x.norm() / len(x)**.5


# ---- A single amplitude convention for the entire native depth
def treatments(
    v: View, y: Tensor, p: Tensor, m: Tensor, order: Tensor, *, small: bool,
) -> Iterator[tuple[str, Tensor]]:
    """Preserve native signal magnitude without probing the model with synthetic labels."""
    a, b, _, _, ref = separate(v, y, p, m, order)
    yield "on", .25 * (a + b)
    delta, log, residual, all_scores = inputs(p, m, y, order)
    h = v.h[0, :v.k].float()
    amplitude = _norm(h) / 8.
    pair = paired(log, residual, delta, order)

    def lift(x: Tensor, seed: int = 5119) -> Tensor:
        matrix = walsh(x.size(1), h.size(1), h.device, seed)
        return amplitude * (rescale(x, delta, order) @ matrix)

    primary = 2.**.5 * lift(pair)
    yield "pair", primary
    yield "summands", 2.**.5 * lift(all_scores)
    yield "log", 2.**.5 * lift(log)
    yield "residual", 2.**.5 * lift(residual)
    yield "projected", .25 * rescale(primary, a+b, order)
    yield "native", amplitude * (rescale(a, delta, order) + rescale(b, delta, order))
    yield "reference", .25 * 2.**.5 * rescale(primary, ref, order)
    if not small:
        for seed in (11, 42, 6701):
            yield f"pair_{seed}", 2.**.5 * lift(pair, seed)
        yield "half", .5 * primary
        yield "double", 2. * primary
        yield "more", 1.5 * primary
        yield "reverse", -primary
        # Preserve query and support group correspondence but replace each coordinate
        # using a reference CDF, independently of the query set.
        rank = _copula(torch.cat((log, residual), 1), order)
        q = paired(rank[:, :p.size(1)], rank[:, p.size(1):], delta, order)
        yield "ranks", 2.**.5 * lift(q)
        yield "logranks", 2.**.5 * lift(rank[:, :p.size(1)])
        unit = F.normalize(pair, dim=1)
        yield "unit", 2.**.5 * lift(unit)
        yield "confident", 2.**.5 * lift(unit*delta.norm(dim=1, keepdim=True))
        yield "root", 2.**.5 * lift(pair.sign()*pair.abs().sqrt())


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """One reader, paired intervention and no use of validation targets."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    if any("V" in src or "H" in src for src in args.source):
        augment(data, idx, args.name, args.args[1], parts)
    result = {}
    for source in args.source:
        z, m = fit(parts, source, y, u, order)
        p = (z - prior(labels, ids, z.size(1))).softmax(1)
        logits = {"off": []}
        for v in vs:
            shift = prior(v.y, ids, v.c)
            logits["off"].append(v.forward() + shift)
            for name, value in treatments(v, y, p, m, order, small="small" in args.args):
                logits.setdefault(name, []).append(v.forward(value[None]) + shift)
        for name, fields in logits.items():
            result[f"{source}/only/{name}"] = sum(s[:, v.mapping] for v, s in zip(vs, fields))
            result[f"{source}/60/{name}"] = soft(vs, fields, z[len(ids):], .60)
    return result


if __name__ == "__main__":
    probe.STUDIES.update(frame="study_rars_frame")
    lab.main()
