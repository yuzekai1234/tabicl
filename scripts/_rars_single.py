"""A common likelihood over class-corrected visible and omitted receiver distributions.

    bash scripts/run_rars_lab.sh single1 4 single --panel bins1 --evidence bbank1 \
        --source GNCERB GNCELBR GNCRF GCRB GC+NR+EB --args population1 both cat

Use one coefficient vector per receiver split. Q receives the average of
measurements on U and N. A always receives only out-of-support measurements.
"""

from __future__ import annotations

import argparse

from torch import Tensor

from _rars_families import compare, heads
from _rars_lab import View
from _rars_latin import encoding
from _rars_population import context
from _rars_pressure import controls
from _rars_prune import read
from _rars_value_fit import pooled


# ---- One global set of feature scales
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Compare pooled estimation under the same family sets as separate estimation."""
    u, y, order, a, b, n = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    if len(vs)>1:
        vs = encoding(vs, data, model, raw, "sparse")
    baseline = heads(vs, ids)
    out = {}
    for pattern in args.source:
        for tree in args.args[1:]:
            design = read(a, b, n, pattern, tree)
            fit = pooled(y, u, order, *design)
            logits, parts = fit.logits, fit.parts
            if tree == "none":
                parts = parts[:, :, :-1]
            if args.mode == "single_stress":
                return controls(vs, labels, ids, logits, parts, order)[0]
            results = compare(vs, labels, ids, logits, parts, order, baseline, pattern=="GNCERB")
            for key, val in results.items():
                out[pattern+"_"+tree+"/"+key] = val
    return out
