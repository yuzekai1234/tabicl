"""Separate pre-ICL scope and output scope given one fixed estimate on A.

    RARS_LAB=study_rars_scope bash scripts/run_rars_lab.sh scop1 8 scope \
        --panel bins1 --args population1 shells1 split --source GC+NV+EBH+R:both
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_probe as probe
from _rars_lab import View
from _rars_latin import soft
from _rars_population import context
from _rars_prune import read
from _rars_quota import prior
from _rars_scope import mix, paired
from _rars_unified import class_field, inject
from _rars_value_fit import Readout
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment


def heads(
    vs: list[View], labels: Tensor, ids: Tensor, order: Tensor, score: Readout | None, lam: float = 4.,
) -> list[Tensor]:
    """Use identical native offsets for all alternatives."""
    field = None
    if score is not None:
        p = (score.logits - prior(labels, ids, score.logits.size(1))).softmax(1)
        field = class_field(score.parts, p, labels[ids], order)
    return [v.forward(None if field is None else inject(v.h[0], field, lam=lam)[None]) + prior(v.y, ids, v.c)
            for v in vs]


def _split(
    vs: list[View], labels: Tensor, ids: Tensor, u: Tensor, order: Tensor, design: tuple,
) -> dict:
    k = len(ids)
    pair = paired(labels[ids], u, order, *design)
    blocks = {key: mix(pair, k, key) for key in ("u", "few", "mid", "most", "n", "trees", "local", "direct")}
    results = {}
    for first in ("off", "u", "mid", "n"):
        logits = heads(vs, labels, ids, order, blocks.get(first))
        results[f"only/{first}"] = sum(v[:, view.mapping] for view, v in zip(vs, logits))
        for last, readout in blocks.items():
            if last not in ("u", "mid", "n") and first not in ("u", "mid", "off"):
                continue
            for weight in ((50, 60, 65, 70) if last in ("u", "mid", "n") else (60,)):
                results[f"{weight}/{first}_{last}"] = soft(vs, logits, readout.logits[k:], weight / 100.)
    return results


def _estimate(
    vs: list[View], labels: Tensor, ids: Tensor, u: Tensor, order: Tensor, design: tuple,
) -> dict:
    results = {}
    raw = heads(vs, labels, ids, order, None)
    cases = {"base": {}, "pop": dict(share=.25), "support": dict(share=.75),
             "minor": dict(power=.5), "balanced": dict(power=0.), "major": dict(power=1.5),
             "weak": dict(penalty=1.), "bayes": dict(penalty=16.)}
    for case, params in cases.items():
        pair = paired(labels[ids], u, order, *design, **params)
        r = mix(pair, len(ids), "mid")
        written = heads(vs, labels, ids, order, r)
        for name, values in (("off", raw), ("on", written)):
            results[f"60/{case}_{name}"] = soft(vs, values, r.logits[len(ids):], .6)
    return results


def _tree(
    vs: list[View], labels: Tensor, ids: Tensor, u: Tensor, order: Tensor, design: tuple,
) -> dict:
    from _rars_evidence_transform import regularize
    from _rars_value_fit import pooled

    cases = ("base_base", "base_unit", "base_half", "base_laplace", "base_heavy", "base_root",
             "base_power", "base_asinh", "asinh_asinh", "root_root", "asinh_half", "logit_half")
    results = {}
    raw = heads(vs, labels, ids, order, None)
    for case in cases:
        groups = [regularize(d, case) for d in design]
        r = pooled(labels[ids], u, order, *groups)
        written = heads(vs, labels, ids, order, r)
        for name, values in (("off", raw), ("on", written)):
            results[f"60/{case}_{name}"] = soft(vs, values, r.logits[len(ids):], .6)
    return results


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Inspect scope at fixed terms or recalibrate with fixed source groups, always paired."""
    source, = args.source
    u, _, order, *parts = context(data, args.args[0], idx)
    labels, ids = data["labels"], data["ids"]
    vs = ordered_views(vs, data, model, raw)
    augment(data, idx, args.name, args.args[1], parts)
    design = read(*parts, *source.split(":"))
    from _rars_anchor_law import anchor, blend
    from _rars_copula import copula
    from _rars_posterior_var import laplace
    from _rars_swap_law import swaps

    handlers = dict(split=_split, estimate=_estimate, tree=_tree, anchor=anchor, blend=blend, copula=copula)
    handlers["swaps"] = swaps
    handlers["laplace"] = laplace
    method = handlers[args.args[2]]
    out = method(vs, labels, ids, u, order, design)
    return {source + "/" + key: value for key, value in out.items()}


if __name__ == "__main__":
    probe.STUDIES.update(scope="study_rars_scope")
    lab.main()
