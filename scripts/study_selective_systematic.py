"""Test variance reduction by preserving label-conditional prefix counts.

    RUNNER=study_selective_systematic GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a111_sort \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a111_sort --summary st111_sort
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

from torch import Tensor

import study_selective_anchor as anchor
from study_selective_groups import OUTPUTS, _methods
from study_selective_order import select
from tabicl._model._anchor_systematic import ORDERS, ordered_plan


# ---- Original calibration split and one deep context
SELECTORS = ("sample", "guided", *ORDERS, *("gate" + tag for tag in ORDERS))


def choose(view: anchor.View, k: int, seed: int, selection: str, args: argparse.Namespace) -> Tensor:
    """Use uniform inclusion probabilities within each visible class."""
    if selection in ("sample", "guided"):
        return select(view, k, seed, selection, args)
    return ordered_plan(
        view.x[:len(view.y)], view.y, view.clf.n_classes_, k, seed, args.limit,
        selection.removeprefix("gate"), selection.startswith("gate"),
    ).ids


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, choose)


def main() -> None:
    """Control class quotas, probe rows and retrieval as support identities change."""
    p = anchor.parser(SELECTORS)
    p.set_defaults(selectors=["sample", "guided", *ORDERS])
    p.add_argument("--modes", nargs="+", choices=("base", "axis"), default=["axis"])
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "systematic"))
    methods = tuple(m + "_" + t for m in args.modes for t in OUTPUTS)
    anchor.evaluate(args, methods, _outputs, files)


if __name__ == "__main__":
    main()
