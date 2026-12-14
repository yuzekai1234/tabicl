"""Conditional calibration under the same selection, write map and readout weight.

    bash scripts/run_rars_likelihood_trials.sh pairs marginal first

For every candidate compare the two graph endpoints using exactly the same
shallow score. Keep the raw native and write-only evidence separately.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
import _rars_rei_recipe as recipe
from _rars_lab import View
from _rars_latin import soft
from _rars_matched import calibrate, settings
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from _rars_value_fit import Measurements, Readout
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment


# ---- The same hidden states and prior are shared between fit options
def candidates(
    y: Tensor, u: Tensor, order: Tensor, observations: list[Measurements], mode: str,
) -> Iterator[tuple[str, Readout]]:
    """Use the original likelihood to guard each development panel."""
    locked = recipe.calibrate(y, u, order, observations)
    yield "old", locked
    if mode == "marginal":
        for name, cfg in settings().items():
            current = calibrate(y, u, order, observations, cfg)
            if name == "check":
                if not (torch.equal(locked.logits, current.logits) and torch.equal(locked.parts, current.parts)):
                    raise ValueError("Unmatched likelihood")
            else:
                yield name, current
    elif mode in ("curvature", "saturation"):
        if mode == "saturation":
            from _rars_saturation import proposals
        else:
            from _rars_likelihood_bias import proposals

        for name, current in proposals(y, u, order, observations):
            if name == "check":
                if not (torch.equal(locked.logits, current.logits) and torch.equal(locked.parts, current.parts)):
                    raise ValueError("Unmatched likelihood control")
            else:
                yield name, current
    else:
        raise ValueError(mode)


@torch.no_grad()
def study(args: argparse.Namespace, idx: int, data: dict, model: torch.nn.Module, vs: list[View], raw: Tensor) -> dict:
    """Collect predictions with no internal validation labels in scope."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    vs = ordered_views(vs, data, model, raw)
    augment(data, idx, args.name, args.args[1], parts)
    source, = args.source
    if source != "GC+NV+EBH+R:sqrt":
        raise ValueError(source)
    design = list(read(*parts, source.split(":")[0], "both"))
    shifts = [prior(v.y, ids, v.c) for v in vs]
    off = [v.forward()+s for v, s in zip(vs, shifts, strict=True)]
    out = {}
    original = None
    for name, score in candidates(y, u, order, design, args.args[2]):
        field = recipe.categorical(labels, y, score, order)
        calls = [v.forward(recipe.update(v.h[0], field)[None])+s for v, s in zip(vs, shifts, strict=True)]
        direct = score.logits[len(ids):]
        out[f"{source}/direct/{name}"] = direct
        out[f"{source}/only/{name}"] = sum(s[:, v.mapping] for v, s in zip(vs, calls, strict=True))
        out[f"{source}/late/{name}"] = soft(vs, off, direct, recipe.CLASS_WEIGHT)
        out[f"{source}/60/{name}"] = soft(vs, calls, direct, recipe.CLASS_WEIGHT)
        if args.args[2] in ("curvature", "saturation"):
            if name == "old":
                original = calls, direct
            if original is None:
                raise ValueError("Paired reference missing")
            out[f"{source}/fixed_write/{name}"] = soft(vs, original[0], direct, recipe.CLASS_WEIGHT)
            out[f"{source}/fixed_output/{name}"] = soft(vs, calls, original[1], recipe.CLASS_WEIGHT)
    return out


if __name__ == "__main__":
    probe.STUDIES.update(matched="study_rars_matched")
    lab.main()
