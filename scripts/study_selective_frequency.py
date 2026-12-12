"""Measure whether higher-order evidence from omitted rows helps inside deep ICL.

    RUNNER=study_selective_frequency GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a104_freq \
        --profiles 1/4 1/2 --selectors guided --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a104_freq --summary st104_freq

All input and late features are from U, disjoint from anchors and calibration.
Use the same K, P and query row IDs for the base, ordered evidence, joint
tables and shuffled controls. Keep the full N-based calibration bank unchanged.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from study_selective_groups import _lookup
from study_selective_order import select
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration, _center, neighborhood_terms
from tabicl._model._anchor_frequency import FrequencyMemory, input_group
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_order import ConditionalOrder, reserve
from tabicl._model._anchor_policy import RULES
from tabicl._model._tiled_context import tiled_logits


# ---- Fixed design for alternative inputs and readouts
MODES = ("base", "axis", "freq", "dual", "shuffle", "uniform")
OUTPUTS = {"raw": (), "only": ("signal",), "conditional": ("pool", "delta", "pair"),
           "plus": ("pool", "delta", "pair", "signal")}


def _variants(
    source: RankGroups, target: Tensor, k: int, width: int, args: argparse.Namespace, seed: int,
) -> Iterator[tuple[str, Tensor | None, dict[str, Tensor]]]:
    axis = source.retrieve(target, k, width, "axis")

    def retrieve(guided: bool = True, shuffle: bool = False) -> Tensor:
        bank = FrequencyMemory.fit(
            source.x, source.y, source.classes, seed, args.heads, args.bins, args.depth,
            guided=guided, shuffle=shuffle,
        )
        return bank.retrieve(target)

    data = retrieve()
    group = input_group(data, k, width)
    signal = {f"signal{i}": value[k:] for i, value in enumerate(data.unbind(-1))}
    for mode in args.modes:
        if mode == "base":
            extra = None
        elif mode == "axis":
            extra = axis
        elif mode == "freq":
            extra = group
        else:
            added = group
            if mode == "shuffle":
                added = input_group(retrieve(shuffle=True), k, width)
            elif mode == "uniform":
                added = input_group(retrieve(guided=False), k, width)
            elif mode != "dual":
                raise ValueError("Unknown frequency input mode")
            extra = torch.cat((axis, added), dim=2)
        yield mode, extra, signal


def experiment(
    view: anchor.View,
    ids: Tensor,
    ledger: anchor.DeepLedger,
    args: argparse.Namespace,
    seed: int,
    variants: Callable,
    outputs: dict[str, tuple],
    backbone: Callable | None = None,
) -> Iterator[tuple]:
    """Compare disjoint U memories with the same output corrections and full data ledger."""
    n, c, k = len(view.y), view.clf.n_classes_, len(ids)
    x, y = view.x[:n], view.y
    probes = reserve(n, k, seed, args.limit, x.device)
    p, query = len(probes), view.x[n:]
    source = RankGroups.fit(x, y, c, ids, probes, seed)
    index = RetrievalCalibration.fit(
        x, y, c, ids, probes, seed, args.adapt, True, getattr(args, "representation", "linear"),
    )
    v = index.visible
    if index.column is None:
        raise ValueError("This study requires 128 visible rows")
    order = ConditionalOrder.fit(x[v], y[v], c, seed, index.column)
    pair_cal = order.terms(x[v], y[v], x[probes], c)
    pair_query = order.terms(x, y, query, c)
    neighbors = torch.cat((_lookup(index, x[probes], True), _lookup(index, query, False)))
    target = torch.cat((x[ids], x[probes], query))
    clf = view.clf
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    for mode, extra, signal in variants(source, target, k, width, args, seed):
        model = clf.model_ if backbone is None else backbone(mode)

        def run() -> Tensor:
            out = tiled_logits(
                model, target[None], y[ids][None], clf.inference_config_, c, view.precision, extra_groups=extra,
            )
            return out[0].float() / clf.softmax_temperature

        measured = ledger if backbone is None else anchor.DeepLedger(model.icl_predictor)
        scores, costs = measured.measure(run)
        all_terms = {"deep": _center(scores), **neighborhood_terms(scores, y, ids, neighbors), **signal}
        fit = {key: val[:p] for key, val in all_terms.items()} | pair_cal
        predict = {key: val[p:] for key, val in all_terms.items()} | pair_query
        params = dict(probes=p, source=len(source.y), first=source.order.first, second=source.order.second,
                      detail=source.order.detail, groups_added=0 if extra is None else extra.size(2))
        for tag, prefixes in outputs.items():
            logits = scores[p:]
            if prefixes:
                model = Calibration.fit(fit, y[probes], prefixes, args.penalty)
                logits = model.apply(predict)
            yield mode + "_" + tag, logits[None], costs, params


def _methods(view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace,
             seed: int) -> Iterator[tuple]:
    return experiment(view, ids, ledger, args, seed, _variants, OUTPUTS)


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, select)


def settings(modes: tuple) -> argparse.ArgumentParser:
    """Use the same calibration fold, support-only metric and ridge penalty."""
    p = anchor.parser(RULES)
    p.add_argument("--modes", nargs="+", choices=modes, default=list(modes))
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    return p


def main() -> None:
    """Evaluate single-context input groups from several orders of joint counts."""
    p = settings(MODES)
    p.add_argument("--heads", type=int, default=48)
    p.add_argument("--bins", type=int, default=8)
    p.add_argument("--depth", type=int, default=4)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    sources = (Path(__file__), Path(__file__).with_name("study_selective_order.py"),
               Path(__file__).with_name("study_selective_groups.py"))
    methods = tuple(m + "_" + t for m in args.modes for t in OUTPUTS)
    anchor.evaluate(args, methods, _outputs, sources)


if __name__ == "__main__":
    main()
