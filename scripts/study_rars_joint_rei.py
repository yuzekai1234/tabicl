"""Training-only investigation of task-independent injection on frozen classification views.

    RARS_LAB=study_rars_joint_rei bash scripts/run_rars_lab.sh rid1 8 joint_rei \
        --panel bins1 --args population1 shells1 sweep --source GC+NV+EBH+R:both
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from types import MethodType

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_population import context
from _rars_quota import prior
from _rars_rei import Field, categorical, fixed, sweep
from _rars_geometry import fields
from study_rars_omission import augment, fit
from study_rars_routes import displacement


# ---- Deterministic coded marginals, identical for every path
def _ordered(v: View, prob: Tensor) -> Tensor:
    return torch.stack([prob.index_select(1, index).sum(1) for index in v._fixed_indices], dim=1)


def ordered_views(vs: list[View], data: dict, model, raw: Tensor) -> list[View]:
    """Resolve the native digit order before any residual experiment."""
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
        for v in vs:
            v._fixed_indices = [torch.where(v.mapping == j)[0] for j in range(v.c)]
            v.project = MethodType(_ordered, v)
    return vs


def messages(v: View, field: Field, mode: str, p: Tensor) -> Iterator[tuple[str, Tensor]]:
    """Vary only the common representation update for a fixed score field."""
    if mode == "transfer":
        from _rars_transfer_rei import transfer
        yield "iso", fixed(v.h[0], field)
        yield from transfer(v.h[0].float(), field)
    elif mode == "leverage":
        from _rars_leverage import leverage
        yield "iso", fixed(v.h[0], field)
        yield from leverage(v.h[0], field)
    elif mode == "screen":
        from _rars_unified import EvidenceField
        from _rars_injection_dev import screen
        from _rars_value_write import _scale
        yield "iso", fixed(v.h[0], field)
        scores = _scale(field.terms, field.signal, field.order)
        yield from screen(v.h[0], EvidenceField(scores, field.order))
    elif mode == "information":
        from _rars_information import category
        yield from category(v.h[0], field, p)
    elif mode == "folded":
        from _rars_unified import EvidenceField
        from _rars_folded import folded
        from _rars_value_write import _scale
        scores = _scale(field.terms, field.signal, field.order)
        yield from folded(v.h[0], EvidenceField(scores, field.order))
    elif mode == "deflate":
        from _rars_unified import EvidenceField
        from _rars_deflate import deflate
        from _rars_value_write import _scale
        scores = _scale(field.terms, field.signal, field.order)
        yield from deflate(v.h[0], EvidenceField(scores, field.order))
    elif mode == "link":
        from _rars_links import class_link
        yield from class_link(v.h[0], field)
    elif mode == "geometry":
        yield from fields(v.h[0].float(), fixed(v.h[0], field), field.order)
    elif mode == "sweep":
        yield from sweep(v.h[0], field)
    else:
        raise ValueError(mode)


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Paired fixed coefficients and exact same evidence across every arm."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    vs = ordered_views(vs, data, model, raw)
    augment(data, idx, args.name, args.args[1], parts)
    out = {}
    for source in args.source:
        if source.endswith(":sqrt"):
            from _rars_evidence_transform import regularize
            from _rars_prune import read
            from _rars_value_fit import pooled

            groups = read(*parts, source.split(":")[0], "both")
            result = pooled(y, u, order, *[regularize(g, "base_root") for g in groups])
            z, m = result.logits, result.parts
        else:
            z, m = fit(parts, source, y, u, order)
        p = (z - prior(labels, ids, z.size(1))).softmax(1)
        field = categorical(y, p, m, order)
        logits = {}
        for v in vs:
            shift = prior(v.y, ids, v.c)
            logits.setdefault("off", []).append(v.forward() + shift)
            ref = displacement(v, y, p, m, order, False)
            logits.setdefault("old", []).append(v.forward(ref[None]) + shift)
            for name, d in messages(v, field, args.args[2], p):
                if name == "iso" and source.endswith(":cat"):
                    assert torch.equal(d, displacement(v, y, p, m, order, True))
                logits.setdefault(name, []).append(v.forward(d[None]) + shift)
        for arm, fields in logits.items():
            out[f"{source}/only/{arm}"] = sum(s[:, v.mapping] for v, s in zip(vs, fields))
            out[f"{source}/60/{arm}"] = soft(vs, fields, z[len(ids):], .6)
    return out


if __name__ == "__main__":
    probe.STUDIES.update(joint_rei="study_rars_joint_rei")
    lab.main()
