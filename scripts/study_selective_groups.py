"""Test frozen rank evidence groups independently of output calibration.

    RUNNER=study_selective_groups GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a97_groups \
        --profiles 1/4 1/2 --selectors impact sample --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a97_groups --summary st97_groups

The bank for additional inputs strictly excludes both deep supports and
calibration queries. All methods have identical K and P, including base.
Separate the contribution of unmodified raw features, disconnected feature
groups, the all-row posterior, and the conditional rank at the readout.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from study_selective_order import select
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration, _center, neighborhood_terms
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_order import ConditionalOrder, reserve
from tabicl._model._anchor_policy import RULES
from tabicl._model._routed_search import nearest_keys, score_cells
from tabicl._model._tiled_context import tiled_logits


# ---- Cache only the shallow diagnostics that are invariant to the deep readout
MODES = ("base", "zero", "code", "axis", "shuffle", "pair", "joint")
OUTPUTS = {"raw": (), "local": ("pool", "delta"), "conditional": ("pool", "delta", "pair")}


def _lookup(index: RetrievalCalibration, query: Tensor, calibration: bool) -> Tensor:
    metric = index.memory
    z = ((query.float() - metric.mean) / metric.scale).clamp(-6, 6)
    bank = metric.bank if calibration else ((index.x.float() - metric.mean) / metric.scale).clamp(-6, 6)
    rows = nearest_keys(bank, z, 64, score_cells(bank), precision=metric.precision)
    return index.visible[rows] if calibration else rows


def _methods(
    view: anchor.View,
    ids: Tensor,
    ledger: anchor.DeepLedger,
    unused,
    args: argparse.Namespace,
    seed: int,
) -> Iterator[tuple]:
    n, c, k = len(view.y), view.clf.n_classes_, len(ids)
    x, y = view.x[:n], view.y
    probes = reserve(n, k, seed, args.limit, x.device)
    p, query = len(probes), view.x[n:]
    source = RankGroups.fit(x, y, c, ids, probes, seed)
    index = RetrievalCalibration.fit(x, y, c, ids, probes, seed, args.adapt, True)
    v = index.visible
    order = ConditionalOrder.fit(x[v], y[v], c, seed, index.column)
    pair_cal = order.terms(x[v], y[v], x[probes], c)
    pair_query = order.terms(x, y, query, c)
    neighbors = torch.cat((_lookup(index, x[probes], True), _lookup(index, query, False)))
    target = torch.cat((x[ids], x[probes], query))
    clf = view.clf
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    for mode in args.modes:
        extra = None if mode == "base" else source.retrieve(target, k, width, mode)

        def run() -> Tensor:
            out = tiled_logits(
                clf.model_, target[None], y[ids][None], clf.inference_config_, c, view.precision, extra_groups=extra,
            )
            return out[0].float() / clf.softmax_temperature

        scores, costs = ledger.measure(run)
        all_terms = {"deep": _center(scores), **neighborhood_terms(scores, y, ids, neighbors)}
        fit = {key: val[:p] for key, val in all_terms.items()} | pair_cal
        predict = {key: val[p:] for key, val in all_terms.items()} | pair_query
        params = dict(probes=p, source=len(source.y), first=source.order.first, second=source.order.second,
                      detail=source.order.detail, groups_added=0 if extra is None else extra.size(2))
        for tag, prefixes in OUTPUTS.items():
            logits = scores[p:]
            if prefixes:
                model = Calibration.fit(fit, y[probes], prefixes, args.penalty)
                logits = model.apply(predict)
            yield mode + "_" + tag, logits[None], costs, params


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, select)


def main() -> None:
    """Evaluate the same output and input combinations for each choice of anchors."""
    p = anchor.parser(RULES)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    sources = (Path(__file__), Path(__file__).with_name("study_selective_order.py"))
    methods = tuple(m + "_" + t for m in args.modes for t in OUTPUTS)
    anchor.evaluate(args, methods, _outputs, sources)


if __name__ == "__main__":
    main()
