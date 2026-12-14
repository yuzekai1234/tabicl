"""Test class-balanced calibration under different reference-set sizes.

    RARS_LAB=study_rars_invariance bash scripts/run_rars_lab.sh invariant1 4 invariant \
        --panel bins1 --args population1 shells1 --source GNCERB:both GC+NV+EBH+R:cat

See _rars_domain_fit.py. Internal folds only, no use of test labels.
"""

from __future__ import annotations

import argparse
from typing import Iterator

from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
from _rars_domain_fit import invariant
from _rars_lab import View
from _rars_latin import encoding, soft
from _rars_law import separate
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from _rars_value_fit import Readout, calibrate, pooled
from study_rars_omission import augment


# ---- Orthogonal controls for source mixture and score drift
def configurations(
    y: Tensor, u: Tensor, order: Tensor, sets: tuple, broad: bool,
) -> Iterator[tuple[str, Readout]]:
    """Keep all raw measurements, solve each arm independently, no outer selection."""
    args = y, u, order, *sets
    yield "dual", calibrate(*args).combine()
    yield "pooled", pooled(*args)
    yield "unbalanced", invariant(*args, treatment="unbalanced", strength=0.)
    yield "size", invariant(*args, share=None, strength=0.)
    yield "global", invariant(*args)
    yield "conditional", invariant(*args, treatment="conditional")
    yield "center", invariant(*args, treatment="center")
    yield "extrapolate", invariant(*args, treatment="extrapolate")
    if broad:
        yield "size_invariant", invariant(*args, share=None)
        yield "unbalanced_invariant", invariant(*args, treatment="unbalanced")
        yield "weak", invariant(*args, strength=.1)
        yield "strong", invariant(*args, strength=10.)
        yield "conditional_weak", invariant(*args, strength=.1, treatment="conditional")
        yield "conditional_strong", invariant(*args, strength=10., treatment="conditional")


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Every comparison has a matching direct fusion and direct-only output."""
    u, y, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs) > 1:
        vs = encoding(vs, data, model, raw, "sparse")
    if any("V" in src or "H" in src for src in args.source):
        augment(data, idx, args.name, args.args[1], parts)
    result = {}
    shift = [prior(v.y, ids, v.c) for v in vs]
    frozen = [v.forward() + s for v, s in zip(vs, shift)]
    for source in args.source:
        spec, tree = source.split(":")
        sets = read(*parts, spec, tree)
        for name, field in configurations(y, u, order, sets, "small" not in args.args):
            z, m = field.logits, field.parts
            p = (z-prior(labels, ids, z.size(1))).softmax(1)
            heads = []
            for v, correction in zip(vs, shift):
                a, b, *_ = separate(v, y, p, m, order)
                heads.append(v.forward(.25*(a+b)[None]) + correction)
            result[f"{source}/direct/{name}"] = z[len(y):]
            result[f"{source}/60/{name}_off"] = soft(vs, frozen, z[len(y):], .60)
            result[f"{source}/60/{name}_on"] = soft(vs, heads, z[len(y):], .60)
    return result


if __name__ == "__main__":
    probe.STUDIES.update(invariant="study_rars_invariance")
    lab.main()
