"""Row geometry versus class directions. Training-only, post-lock diagnostic.

    RARS_LAB=study_rars_relations bash scripts/run_rars_lab.sh relations1 4 relations \
        --panel bins1 --args population1 shells1 --source GC+NV+EBH+R:cat

The shared treatment maps the same row relation into both sides of the
frozen interaction. The control uses the same late score, order and code.
The joint field is defined before any digit reduction, retaining distinctions
between original classes hidden behind a common native digit. No tuning
uses the official scores.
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
from study_rars_spectrum import directions


# ---- An isometry up to 64 dimensions, then a normalized random projection
@lru_cache(maxsize=192)
def frame(d: int, r: int, device: torch.device, seed: int) -> Tensor:
    """Map rows into a fixed shared auxiliary space without using any labels."""
    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn((r, d), generator=gen, device=device)
    if d <= r:
        a, b = torch.linalg.qr(w)
        return (a * b.diagonal().sign()).T
    return w.T / r**.5


def _center(v: Tensor) -> Tensor:
    return v - v.mean(1, keepdim=True)


def _correlate(x: Tensor, order: Tensor) -> Tensor:
    k = len(order)
    z = torch.empty_like(x)
    for idx, dest in [(i, i) for i in order.tensor_split(2)] + [(order, slice(k, None))]:
        rows = x[idx]
        mu = rows.mean(0)
        weight = rows.std(0, unbiased=False).clamp_min(.1)
        z[dest] = ((x[dest]-mu) / weight).clamp(-6., 6.)
    return z


def statistics(p: Tensor, m: Tensor, target: Tensor, order: Tensor) -> dict[str, Tensor]:
    """Compare posterior-only, zero-sum, and uncompressed contribution geometry."""
    pi = F.one_hot(target, p.size(1)).float().mean(0)
    log = _center(p.clamp_min(.0001).log() - pi.clamp_min(.0001).log())
    scores = _center(m)
    delta = scores - scores.mean(2, keepdim=True)
    fisher = p.sqrt()[..., None] * (m - (p[..., None]*m).sum(1, keepdim=True))
    return dict(log=log, residual=delta.flatten(1), all=scores.flatten(1),
                standardized=_correlate(scores.flatten(1), order), fisher=fisher.flatten(1),
                hellinger=p.sqrt()-pi.sqrt(), probability=p-pi)


def _rotate(x: Tensor, width: int, seed: int) -> Tensor:
    return x @ frame(x.size(1), width, x.device, seed)


# ---- The amplitude is established on support rows only and unchanged across directions.
def treatments(
    v: View, p: Tensor, parts: Tensor, target: Tensor, order: Tensor, limit: bool,
) -> Iterator[tuple[str, Tensor]]:
    """Identity, projected label transfer, and direct embedding of the joint feature matrix."""
    first, last, _, _, ref = separate(v, target, p, parts, order)
    full = first + last
    yield "on", full
    space = directions(v.pred)
    main = space["all_pos_64"]
    proj = rescale((full @ main) @ main.T, full, order)
    yield "spectrum", rescale(full + proj, full, order)
    raw = statistics(p, parts, target, order)
    r = main.size(1)
    sketches = {k: _rotate(value, r, 5119) for k, value in raw.items()}
    pair = torch.cat((rescale(raw["log"], ref, order), rescale(raw["residual"], ref, order)), 1)
    sketches["pair"] = _rotate(pair, r, 5119)
    for label, vec in sketches.items():
        if limit and label not in {"pair", "all", "residual", "standardized"}:
            continue
        scale = rescale(vec, full, order)
        yield label + "_pos", scale @ main.T
        if label in ("residual", "all", "pair"):
            yield label + "_iso", scale @ space["iso_64"].T
            if not limit:
                yield label + "_neg", scale @ space["all_neg_64"].T
                yield label + "_null", scale @ space["all_null_64"].T
                yield label + "_reverse", -scale @ main.T
                other = _rotate(pair if label == "pair" else raw[label], r, 6701)
                yield label + "_other", rescale(other, full, order) @ main.T
            msg = scale @ main.T
            yield label + "_blend", rescale(full + msg, full, order)
            yield label + "_half", .5 * msg
            yield label + "_more", 1.5 * msg


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Fit on internal training rows. Do not access any validation labels."""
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
            for name, value in treatments(v, p, m, labels[ids], order, "limit" in args.args):
                logits.setdefault(name, []).append(v.forward(.25 * value[None]) + shift)
        for name, fields in logits.items():
            result[f"{source}/only/{name}"] = sum(s[:, v.mapping] for v, s in zip(vs, fields))
            result[f"{source}/60/{name}"] = soft(vs, fields, z[len(ids):], .60)
    return result


if __name__ == "__main__":
    probe.STUDIES.update(relations="study_rars_relations")
    lab.main()
