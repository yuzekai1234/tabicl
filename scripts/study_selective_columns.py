"""Probe cross-fitted evidence columns on identical K real supports.

    RUNNER=study_selective_columns GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a91_columns \
        --selectors sample --profiles 1/4 1/2 --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a91_columns --summary st91_columns

No probe queries here. Omitted rows play exactly one role in the predictor,
providing the memory for the extra columns. Global preprocessing and the
initial stratified draw still use the training split.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from tabicl._model._anchor_columns import OmittedBank, append_evidence
from tabicl._model._anchor_memory import _complement


# ---- Evidence as predictors
COLUMNS = {
    "axis": ("axis8", "axis32"),
    "hash": ("vote",),
    "exact": ("vote",),
    "hashed": ("vote", "axis8", "axis32"),
    "mix": ("vote", "axis8", "axis32"),
    "shuffle": ("vote", "axis8", "axis32"),
    "scales": ("vote", "axis2", "axis8", "axis32", "axis128"),
}


def _methods(
    view: anchor.View,
    ids: Tensor,
    ledger: anchor.DeepLedger,
    unused,
    args: argparse.Namespace,
    seed: int,
) -> Iterator[tuple]:
    dropped = _complement(ids[None], len(view.y))[0]
    bank = OmittedBank.fit(view.x[dropped], view.y[dropped], view.clf.n_classes_, seed, args.adapt)
    target = torch.cat((view.x[ids], view.x[len(view.y):]))

    def run(x: Tensor) -> tuple[Tensor, dict]:
        return ledger.measure(lambda: anchor.setup._predict(view.clf, x, view.y[ids], view.precision)[None])

    score, costs = run(target)
    yield "subset", score, costs, {}
    cache = {}
    for tag in args.columns:
        lookup = "hash" if tag.startswith("hash") else "exact"
        if lookup not in cache:
            ids_u = bank.neighbors(target, lookup)
            cache[lookup] = bank.features(target, ids_u)
            if lookup == "exact" and "shuffle" in args.columns:
                cache["shuffle"] = bank.features(target, ids_u, True)
        data = cache["shuffle" if tag == "shuffle" else lookup]
        values = append_evidence(target, len(ids), tuple(data[key] for key in COLUMNS[tag]))
        score, costs = run(values)
        yield tag, score, costs, {"extra_features": values.size(1) - target.size(1), "axis": bank.column}


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None)


def main() -> None:
    """Evaluate frozen TabICL with additional retrieved features."""
    p = anchor.parser()
    p.set_defaults(selectors=["sample"])
    p.add_argument("--adapt", type=int, default=16)
    p.add_argument("--columns", nargs="+", choices=COLUMNS, default=list(COLUMNS))
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    anchor.evaluate(args, ("subset", *args.columns), _outputs, (Path(__file__),))


if __name__ == "__main__":
    main()
