"""Compare locally gated readouts at fixed global and active support sets.

    RUNNER=study_selective_conditional GPUS=3,4,5,6,7 bash scripts/study_selective.sh a135_gate \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 312 873 --selectors floor2048 --balance_jobs
    python scripts/study_selective_anchor.py --name a135_gate --summary st135_gate

The exact-match and conditional channels are built without calibration
labels when scoring the probes. Each query reads one compressed search
and uses the same precomputed K-row context. No query batch statistics.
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
from tabicl._model._anchor_calibration import Calibration
from tabicl._model._anchor_conditional import MODES, gate_values, interactions
from tabicl._model._anchor_equality import EqualRows, equality_group
from tabicl._model._anchor_metric import MetricReader
from tabicl._model._anchor_ties import TiedRows
from tabicl._model._routed_search import nearest_keys, score_cells


# ---- A133 with a single sparse vote table per feature address
TERMS = ("pool", "delta", "pair", "exact")


def tied_features(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, args: argparse.Namespace, seed: int,
) -> tuple:
    """Keep the neural logits and all neighborhood choices constant across calibrators."""
    x, y, c, v, probes, query, scores, costs, params, prefix, pair_cal, pair_query = features(
        view, ids, ledger, args, seed,
    )
    p = len(probes)
    reader = MetricReader.fit(x, y, c, v, seed, args.representation, 16)
    selected = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    selected[ids] = True

    def basis(target: Tensor, logits: Tensor, population: Tensor, pair: dict) -> tuple[dict, int]:
        local, labels = x[population], y[population]
        bank = TiedRows.build(local, labels, c, selected[population], seed)
        key = reader._transform(local[bank.representative])
        z = reader._transform(target)
        near = nearest_keys(key, z, 64, score_cells(key), precision=reader.metric.precision)
        terms = bank.terms(logits, near, args.ties)
        exact = equality_group(EqualRows.build(local, labels, c, seed).counts(target), "label")
        return terms | pair | {"exact1": exact[..., 0], "exact16": exact[..., 1]}, len(key)

    all_rows = torch.arange(len(y), device=y.device)
    train, n_fit = basis(x[probes], scores[:p], v, pair_cal)
    test, n_eval = basis(query, scores[p:], all_rows, pair_query)
    train = {"deep": prefix["deep"][:p]} | train
    test = {"deep": prefix["deep"][p:]} | test
    params.update(cal_keys=n_fit, pred_keys=n_eval)
    return train, test, y[probes], costs, params


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    fit, predict, target, costs, params = tied_features(view, ids, ledger, args, seed)
    fit_gate, test_gate = gate_values(fit), gate_values(predict)
    for mode in MODES:
        train = fit | interactions(fit, fit_gate, mode, args.strength)
        test = predict | interactions(predict, test_gate, mode, args.strength)
        head = Calibration.fit(train, target, (*TERMS, "gate"), args.penalty)
        yield mode, head.apply(test)[None], costs, params | dict(coefficients=len(head.names))


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, _choose)


def main() -> None:
    """Intervene only on the probe readout without changing the actual retrieval geometry."""
    p = anchor.parser(RULES)
    p.set_defaults(selectors=["floor2048"], modes=["gated"], base="guided")
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--representation", choices=["hybrid", "normal"], default="hybrid")
    p.add_argument("--ties", choices=["unique", "expand"], default="unique")
    p.add_argument("--strength", type=float, default=.5)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "duplicates", "floor", "allocation", "metric",
                               "conditional"))
    anchor.evaluate(args, tuple(MODES), _outputs, files)


if __name__ == "__main__":
    main()
