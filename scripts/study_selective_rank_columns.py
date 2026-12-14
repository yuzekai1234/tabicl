"""Test what the rank memory conveys to a frozen single-context TabICL.

    RUNNER=study_selective_rank_columns GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a94_rank \
        --profiles 1/4 1/2 --selectors sample --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a94_rank --summary st94_rank

The geometry is always fitted on omitted rows. Shuffled labels keep that
geometry. The code control uses no value labels at lookup. Zero columns
measure the perturbation of circular raw feature groups by appended columns.
No row from the memory is a deep key, a probe or a query. No K by N search.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from tabicl._model._anchor_calibration import _rank_terms
from tabicl._model._anchor_columns import append_evidence
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_order import ConditionalOrder
from tabicl._model._axis_regions import column_scale_gain
from tabicl._model._rank_memory import _bounds


# ---- Separate new dimensions, equality cues, and retrieved labels
MODES = ("zero", "code", "shuffle", "axis", "pair", "both", "wide", "short", "reverse", "wrong")


def _fingerprint(x: Tensor, query: Tensor, column: int, columns: int, seed: int) -> tuple[Tensor, ...]:
    """Identical values get identical random features, including in other batches."""
    ordered = x[:, column].reshape(1, -1).contiguous().sort(1).values
    left, right = _bounds(ordered, query[:, column:column + 1])
    gen = torch.Generator(device=x.device).manual_seed(seed)
    random = torch.randn(2 * len(x) + 1, columns, 2, generator=gen, device=x.device)
    return random[(left + right)[0]].unbind(1)


def _methods(
    view: anchor.View,
    ids: Tensor,
    ledger: anchor.DeepLedger,
    unused,
    args: argparse.Namespace,
    seed: int,
) -> Iterator[tuple]:
    n, c = len(view.y), view.clf.n_classes_
    dropped = _complement(ids[None], n)[0]
    x, y = view.x[dropped], view.y[dropped]
    targets = torch.cat((view.x[ids], view.x[n:]))
    _, local = column_scale_gain(x, y, c, seed)
    first = int(local.argmax())
    order = ConditionalOrder.fit(x, y, c, seed, first)
    gen = torch.Generator(device=x.device).manual_seed(seed + 7)
    random = y[torch.randperm(len(y), generator=gen, device=x.device)]
    axis = _rank_terms(x, y, targets, c, first)
    pair = order.terms(x, y, targets, c)
    permuted = _rank_terms(x, random, targets, c, first)
    wrong = _rank_terms(x, y, targets, c, int(local.argmin()))
    matched = tuple(permuted.values())
    reverse = ConditionalOrder(order.second, first, 0., 0.).terms(x, y, targets, c)
    matrices = {
        "axis": tuple(axis.values()), "pair": tuple(pair.values()), "shuffle": matched,
        "code": _fingerprint(x, targets, first, len(axis) * (1 if c == 2 else c), seed),
        "zero": tuple(torch.zeros_like(t) for t in matched),
        "both": (axis["axis8"], axis["axis32"], pair["pair8"], pair["pair32"]),
        "wide": (axis["axis32"], axis["axis128"]), "short": (axis["axis2"], axis["axis8"]),
        "reverse": tuple(reverse.values()), "wrong": tuple(wrong.values()),
    }
    extra = {**vars(order), "best": float(local.max()), "worst": float(local.min())}
    for tag in ("subset", *args.modes):
        z = targets if tag == "subset" else append_evidence(targets, len(ids), matrices[tag])
        score, costs = ledger.measure(lambda: anchor.setup._predict(view.clf, z, view.y[ids], view.precision))
        yield tag, score[None], costs, extra | dict(extra_features=z.size(1) - targets.size(1))


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None)


def main() -> None:
    """Compare the frozen input-only transfer controls."""
    p = anchor.parser()
    p.set_defaults(selectors=["sample"])
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    anchor.evaluate(args, ("subset", *args.modes), _outputs, (Path(__file__),))


if __name__ == "__main__":
    main()
