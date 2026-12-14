"""Test low-rank correlation learning on K-matched exact searches.

    RUNNER=study_selective_oblique GPUS=1,2,3 bash scripts/study_selective.sh a126_oblique \
        --profiles 1/4 1/8 --sample_seeds 17 71 209 --selectors floor2048 --balance_jobs
    python scripts/study_selective_anchor.py --name a126_oblique --summary st126_oblique

The supervised and randomized controls keep the same diagonal estimate
of column precision. The projection changes only how shallow labels are
located. It is fitted with no outer probes or prediction requests.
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
from tabicl._model._anchor_metric import MetricReader
from tabicl._model._anchor_oblique import ObliqueKeys


# ---- Preserve the features reaching deep supports
MODES = ("base", "random", "shuffle", "weak", "strong", "short", "long", "wide", "narrow", "linear")
POOL = ("pool", "pair")
MIX = (*POOL, "delta")


def _keys(
    x: Tensor, y: Tensor, c: int, visible: Tensor, seed: int, args: argparse.Namespace,
) -> Iterator[tuple]:
    reader = MetricReader.fit(x, y, c, visible, seed, args.representation, 16)
    yield "base", reader, None, 0.
    yield "random", reader, ObliqueKeys.fit(reader, seed, 16, 0), 16.
    yield "shuffle", reader, ObliqueKeys.fit(reader, seed, 16, 24, shuffle=True), 1.
    chosen = ObliqueKeys.fit(reader, seed)
    yield "weak", reader, chosen, .25
    yield "strong", reader, chosen, 1.
    for name, rank, steps in (("short", 16, 8), ("long", 16, 64), ("wide", 48, 24), ("narrow", 4, 24)):
        yield name, reader, ObliqueKeys.fit(reader, seed, rank, steps), 1.
    raw = MetricReader.fit(x, y, c, visible, seed, "linear", 16)
    yield "linear", raw, ObliqueKeys.fit(raw, seed), 1.


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    x, y, c, v, probes, query, scores, costs, params, prefix, pair_cal, pair_query = features(
        view, ids, ledger, args, seed,
    )
    p = len(probes)
    for mode, reader, op, strength in _keys(x, y, c, v, seed, args):
        if op is None:
            near = torch.cat((reader.lookup(x[probes], True), reader.lookup(query, False)))
        else:
            near = torch.cat((op.lookup(reader, x[probes], True, strength), op.lookup(reader, query, False, strength)))
        terms = prefix | neighborhood_terms(scores, y, ids, near)
        fit = {k: v[:p] for k, v in terms.items()} | pair_cal
        test = {k: v[p:] for k, v in terms.items()} | pair_query
        added = 0 if op is None else op.projection.size(1)
        opts = params | dict(rank_added=added, channels=len(reader.metric.precision) + added)
        for tag, keys in (("conditional", MIX), ("pool", POOL)):
            head = Calibration.fit(fit, y[probes], keys, args.penalty)
            yield mode + "_" + tag, head.apply(test)[None], costs, opts


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, _choose)


def main() -> None:
    """Evaluate a single retrieval under progressively richer correlation structure."""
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
                  for part in ("order", "groups", "frequency", "duplicates", "floor", "allocation", "metric", "oblique"))
    methods = tuple(m + "_" + t for m in MODES for t in ("conditional", "pool"))
    anchor.evaluate(args, methods, _outputs, files)


if __name__ == "__main__":
    main()
