"""Compare active-set control variates, exact-row votes and the same global controls.

    RUNNER=study_selective_innovation GPUS=1,2,3 bash scripts/study_selective.sh a127_diff \
        --profiles 1/4 1/8 --sample_seeds 17 71 209 312 873 --selectors floor2048 --balance_jobs
    python scripts/study_selective_anchor.py --name a127_diff --summary st127_diff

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
from tabicl._model._anchor_innovation import correction_terms
from tabicl._model._anchor_metric import MetricReader
from tabicl._model._routed_search import nearest_keys, score_cells


# ---- Same geometry and query bank
POOL = ("pool", "pair")
MIX = (*POOL, "delta")
MODES = {"pool": POOL, "base": MIX, "only": ("match", "pair"), "all": (*MIX, "match", "exact")}
MODES.update({name: (*POOL, name) for name in ("match", "chance", "mass", "active", "error", "exact", "new")})
MODES.update({"add" + name: (*MIX, name) for name in ("match", "exact", "error")})


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    x, y, c, v, probes, query, scores, costs, params, prefix, pair_cal, pair_query = features(
        view, ids, ledger, args, seed,
    )
    p = len(probes)
    reader = MetricReader.fit(x, y, c, v, seed, args.representation, 16)
    active = reader._transform(x[ids])

    def basis(target: Tensor, logits: Tensor, population: Tensor, probe: bool, pair: dict) -> dict:
        complete = reader.lookup(target, probe)
        z = reader._transform(target)
        nearest = nearest_keys(active, z, 64, score_cells(active), precision=reader.metric.precision)
        terms = neighborhood_terms(logits, y, ids, complete)
        terms.update(correction_terms(logits, y, ids, population, complete, ids[nearest]))
        cache = EqualRows.build(x[population], y[population], c, seed)
        votes = equality_group(cache.counts(target), "label")
        # Terms are ordered consistently for every ablation and bank population.
        return terms | pair | {"exact1": votes[..., 0], "exact16": votes[..., 1]}

    all_rows = torch.arange(len(y), device=y.device)
    train = {"deep": prefix["deep"][:p]} | basis(x[probes], scores[:p], v, True, pair_cal)
    test = {"deep": prefix["deep"][p:]} | basis(query, scores[p:], all_rows, False, pair_query)
    for mode, keys in MODES.items():
        head = Calibration.fit(train, y[probes], keys, args.penalty)
        opts = params | dict(second_search=int("match" in keys or "active" in keys), extra_dictionary=int("exact" in keys))
        yield mode, head.apply(test)[None], costs, opts


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, _choose)


def main() -> None:
    """Isolate the contribution of matched active rows and contrastive count normalization."""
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
                               "innovation"))
    anchor.evaluate(args, tuple(MODES), _outputs, files)


if __name__ == "__main__":
    main()
