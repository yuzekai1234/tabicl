"""Measure the effect of averaging arbitrary label choices in tied neighborhoods.

    RUNNER=study_selective_ties GPUS=3,4,5,6,7 bash scripts/study_selective.sh a133_ties \
        --profiles 1/4 1/8 --sample_seeds 17 71 209 312 873 --selectors floor2048 --balance_jobs
    python scripts/study_selective_anchor.py --name a133_ties --summary st133_ties

A single common deep forward is used throughout. No search for P can
access the corresponding labels. The exact-row evidence uses the full
visible table, including the K supports, unlike the input channels.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from study_selective_allocation import RULES, _choose
from study_selective_metric import features
from tabicl._model._anchor_calibration import Calibration, neighborhood_terms
from tabicl._model._anchor_equality import EqualRows, equality_group
from tabicl._model._anchor_ties import TiedRows
from tabicl._model._anchor_metric import MetricReader
from tabicl._model._routed_search import nearest_keys, score_cells


# ---- Keep the exact same active rows, calibration probes and distance parameters
SETS = {"pool": ("pool", "pair"), "base": ("pool", "delta", "pair"),
        "exact": ("pool", "pair", "exact"), "both": ("pool", "delta", "pair", "exact")}
MODES = ("original", "marginal", "expand", "unique")


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    x, y, c, v, probes, query, scores, costs, params, prefix, pair_cal, pair_query = features(
        view, ids, ledger, args, seed,
    )
    p = len(probes)
    reader = MetricReader.fit(x, y, c, v, seed, args.representation, 16)
    selected = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    selected[ids] = True

    def basis(target: Tensor, logits: Tensor, population: Tensor, pair: dict) -> tuple[dict, int]:
        local = x[population]
        bank = TiedRows.build(local, y[population], c, selected[population], seed)
        z = reader._transform(target)
        keys = reader._transform(local)
        full = nearest_keys(keys, z, 64, score_cells(keys), precision=reader.metric.precision)
        short = keys[bank.representative]
        distinct = full if len(short) == len(keys) else nearest_keys(
            short, z, 64, score_cells(short), precision=reader.metric.precision,
        )
        votes = equality_group(EqualRows.build(local, y[population], c, seed).counts(target), "label")
        shared = pair | {"exact1": votes[..., 0], "exact16": votes[..., 1]}
        out = {}
        for mode in MODES:
            if mode == "original":
                terms = neighborhood_terms(logits, y, ids, population[full])
            else:
                terms = bank.terms(logits, full if mode == "marginal" else distinct, mode)
            out[mode] = terms | shared
        return out, len(short)

    all_rows = torch.arange(len(y), device=y.device)
    train, n_fit = basis(x[probes], scores[:p], v, pair_cal)
    test, n_eval = basis(query, scores[p:], all_rows, pair_query)
    for mode in MODES:
        fit = {"deep": prefix["deep"][:p]} | train[mode]
        predict = {"deep": prefix["deep"][p:]} | test[mode]
        for name, keys in SETS.items():
            head = Calibration.fit(fit, y[probes], keys, args.penalty)
            compact = mode in ("expand", "unique")
            opts = params | dict(cal_keys=n_fit if compact else len(v), pred_keys=n_eval if compact else len(y))
            yield mode + "_" + name, head.apply(predict)[None], costs, opts


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, _choose)


def main() -> None:
    """Marginalize label votes at exact feature ties for fixed support and query rows."""
    p = anchor.parser(RULES)
    p.set_defaults(selectors=["floor2048"], modes=["gated"], base="guided")
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--representation", choices=["hybrid", "normal"], default="hybrid")
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "duplicates", "floor", "allocation", "metric",
                               "ties"))
    methods = tuple(f"{mode}_{part}" for mode in MODES for part in SETS)
    anchor.evaluate(args, methods, _outputs, files)


if __name__ == "__main__":
    main()
