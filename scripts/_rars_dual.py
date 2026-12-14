"""Two populations of the same measurements, with direct controls that see both.

    bash scripts/run_rars_lab.sh dual1 4 dual --panel bins1 --evidence bbank1 \
        --source GNCERB --args population1 both

CC evaluates the support only on the omitted rows. NC uses pooled calibration
on all training folds and refreshes all measurements for external queries.
All interventions receive the identical conditional estimates and prior.
"""

from __future__ import annotations

import argparse
import json

import torch
from torch import Tensor

from _rars_cycle import predict
from _rars_families import heads
from _rars_junction import views_and_scores
from _rars_lab import RUNS, View
from _rars_latin import encoding, soft
from _rars_population import context, select
from _rars_pressure import controls


# ---- Fold estimates in the original joint label alphabet
def coupled(
    y: Tensor,
    u: Tensor,
    order: Tensor,
    a: list[Tensor],
    b: list[Tensor],
    n: list[Tensor],
    share: float = .5,
) -> dict:
    """Reuse the same solve for the all-training and the omitted reference."""
    results = predict(y, u, order, a, b, n)
    visible, total = results["visible_old"], results["cycle_all"]
    combined = tuple((1.-share)*x+share*t for x, t in zip(visible, total))
    return {"usual": visible, "cycle_all": total, "average": combined}


def late_grid(
    vs: list[View], baseline: list[Tensor], estimates: dict, k: int,
) -> dict:
    """Control late weight and the allocation between the two sources without any change to the native input."""
    out = {}
    u, n = [estimates[t][0][k:] for t in ("usual", "cycle_all")]
    for rel in (0, 25, 50, 75, 100):
        z = u.lerp(n, .01*rel)
        for weight in (40, 50, 55, 60, 65, 70, 75, 80, 90):
            out[f"late{rel}/{weight}"] = soft(vs, baseline, z, .01*weight)
    return out


# ---- Shared evidence, selectable contrasts
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Paired stress test or alternate writeback-only diagnostics."""
    u, y, order, a, b, n = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs)>1:
        vs = encoding(vs, data, model, raw, "sparse")
    base = heads(vs, ids)
    stats = select(a, b, n, args.source[0], args.args[1])
    outcomes = coupled(y, u, order, *stats)
    z, parts = outcomes["average"]
    if args.mode == "dual_exchange":
        return views_and_scores(vs, labels, ids, order, outcomes, base)
    predictions, gram = controls(vs, labels, ids, z, parts, order)
    predictions.update(late_grid(vs, base, outcomes, len(ids)))
    record = dict(id=idx, suite=data["meta"]["suite"], dataset=data["meta"]["dataset"], grams=gram)
    with (RUNS / args.name / f"geometry_{args.worker}.jsonl").open("a") as fp:
        fp.write(json.dumps(record, allow_nan=False)+"\n")
    return predictions
