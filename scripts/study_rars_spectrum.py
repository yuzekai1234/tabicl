"""Training-only matching in frozen, positive and negative query-key subspaces.

    RARS_LAB=study_rars_spectrum bash scripts/run_rars_lab.sh spectrum1 4 spectrum \
        --panel bins1 --args population1 shells1 --source GNCERB:both:dual

The symmetric part of Q^T K after LayerNorm scaling is a proxy for
within-channel affinity. It omits the input-dependent standard deviation,
QASSMax, cross terms with the hidden state and all nonlinear updates.
Precompute orthogonal projectors from frozen weights alone. Match the
norms against the ordinary intervention. No test labels or query moments.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from typing import Iterator

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import separate
from _rars_population import context
from _rars_quota import prior
from _rars_unpool import rescale
from study_rars_omission import augment, fit


# ---- Position-free maps fitted once from the frozen network
@lru_cache(maxsize=1)
def directions(predictor: torch.nn.Module) -> dict[str, Tensor]:
    """Return the same subspaces for every dataset, with random projections as controls."""
    mats, spaces = [], {}
    for block in predictor.tf_icl.blocks:
        q, k, _ = block.attn.in_proj_weight.float().chunk(3, 0)
        gain = block.norm1.weight.float()
        a = q * gain
        b = k * gain
        mat = (a - a.mean(1, keepdim=True)).T @ (b - b.mean(1, keepdim=True))
        mat = mat + mat.T
        mats.append(mat / mat.norm())
    d = len(mats[0])
    g = torch.Generator(device=q.device).manual_seed(6917)
    iso = torch.linalg.qr(torch.randn((d, 128), device=q.device, generator=g)).Q
    for r in (16, 64, 128):
        spaces[f"iso_{r}"] = iso[:, :r]
    groups = {"first": mats[:1], "early": mats[:4], "all": mats, "mid": mats[4:9], "late": mats[8:]}
    for name, layers in groups.items():
        w, v = torch.linalg.eigh(sum(layers).double())
        v = v.float()
        for r in ((16, 64, 128) if name in ("all", "first") else (64,)):
            spaces[f"{name}_pos_{r}"] = v[:, -r:]
            spaces[f"{name}_neg_{r}"] = v[:, :r]
            spaces[f"{name}_null_{r}"] = v[:, w.abs().argsort()[:r]]
    return spaces


def variants(
    v: View, mean: Tensor, detail: Tensor, order: Tensor,
) -> Iterator[tuple[str, Tensor]]:
    """Use only in-context row injections, without changing final logits directly."""
    mixed = mean + detail
    yield "on", mixed
    for name, basis in directions(v.pred).items():
        projection = (mixed @ basis) @ basis.T
        yield name, rescale(projection, mixed, order)
        if name.endswith("_64"):
            yield name + "_remove", rescale(mixed - projection, mixed, order)
            if not name.startswith("iso"):
                gain = rescale(projection, mixed, order)
                yield name + "_plus", rescale(mixed + gain, mixed, order)


# ---- All label access and measurement are confined to the internal training problem
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Keep priors, source, real support, code and readout unchanged for every intervention."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    if any("V" in src or "H" in src for src in args.source):
        augment(data, idx, args.name, args.args[1], parts)
    out = {}
    for source in args.source:
        z, m = fit(parts, source, y, u, order)
        p = (z - prior(labels, ids, z.size(1))).softmax(1)
        logits = {"off": []}
        for v in vs:
            common, contrast, *_ = separate(v, labels[ids], p, m, order)
            offset = prior(v.y, ids, v.c)
            logits["off"].append(v.forward() + offset)
            for name, value in variants(v, common, contrast, order):
                logits.setdefault(name, []).append(v.forward(.25 * value[None]) + offset)
        for name, value in logits.items():
            out[f"{source}/only/{name}"] = sum(scores[:, v.mapping] for v, scores in zip(vs, value))
            out[f"{source}/60/{name}"] = soft(vs, value, z[len(ids):], .60)
    return out


if __name__ == "__main__":
    probe.STUDIES.update(spectrum="study_rars_spectrum")
    lab.main()
