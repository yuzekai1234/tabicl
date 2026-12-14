"""Probe temporal access to the same residual with frozen classification evidence.

    RARS_LAB=study_rars_pulse bash scripts/run_rars_lab.sh pulse1 4 pulse \
        --panel bins1 --args population1 shells1 frame --source GC+NV+EBH+R:cat
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_population import context
from _rars_pulse import pulse
from _rars_quota import prior
from study_rars_omission import augment, fit
from study_rars_routes import displacement


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Fix views, scores, measured displacement and output weight throughout."""
    source, = args.source
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    augment(data, idx, args.name, args.args[1], parts)
    z, m = fit(parts, source, y, u, order)
    p = (z - prior(labels, ids, z.size(1))).softmax(1)
    logits = {}
    for v in vs:
        d = displacement(v, labels[ids], p, m, order, "frame" in args.args)
        a, q = v.active, v.h[:, v.k:]
        offset = prior(v.y, ids, v.c)
        with torch.autocast("cuda"):
            off = torch.cat((a, q), dim=1)
            on = torch.cat(((a.float() + d[None, :v.k]).to(a.dtype), (q.float() + d[None, v.k:]).to(q.dtype)), dim=1)
            answers = pulse(v.pred, off, on, v.k, lambda x: x[0, v.k:, :v.c].float() / v.temperature)
        assert torch.equal(answers["off"], v.forward()) and torch.equal(answers["on"], v.forward(d[None]))
        for arm, value in answers.items():
            logits.setdefault(arm, []).append(value + offset)
    out = {}
    for name, fields in logits.items():
        out[f"{source}/only/{name}"] = sum(s[:, v.mapping] for v, s in zip(vs, fields))
        out[f"{source}/60/{name}"] = soft(vs, fields, z[len(ids):], .6)
    return out


if __name__ == "__main__":
    probe.STUDIES.update(pulse="study_rars_pulse")
    lab.main()
