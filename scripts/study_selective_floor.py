"""Test coverage of rare labels without changing K or the probe split.

    RUNNER=study_selective_floor GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a116_floor \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a116_floor --summary st116_floor

Input groups use the disjoint bank with exact-repeat votes enabled. The
last control adds the visible and selected class frequencies to the small
calibration model. All label counts exclude the reserved probes.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from study_selective_duplicates import _variants
from study_selective_frequency import experiment
from tabicl._model._anchor_calibration import _center
from tabicl._model._anchor_floor import class_floor
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_policy import AnchorPlan


# ---- Replace only the minimum number of active samples
RULES = ("guided", "floor32", "floor128", "floor512", "floor2048")
TERMS = ("pool", "delta", "pair")
OUTPUTS = {"raw": (), "conditional": TERMS, "adjust": (*TERMS, "prior")}


def _choose(view: anchor.View, k: int, seed: int, selection: str, args: argparse.Namespace) -> Tensor:
    n, c = len(view.y), view.clf.n_classes_
    plan = AnchorPlan.build(view.x[:n], view.y, c, k, seed, args.limit, "guided")
    size = 0 if selection == "guided" else int(selection.removeprefix("floor"))
    return class_floor(view.y, plan.ids, plan.probes, c, seed, size)


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    def variants(
        source: RankGroups, target: Tensor, k: int, width: int, options: argparse.Namespace, trial: int,
    ) -> Iterator[tuple]:
        counts = torch.bincount(view.y[ids].long(), minlength=source.classes)
        visible = counts + torch.bincount(source.y.long(), minlength=source.classes)
        base = _center((visible.float() + .5).log()).expand(len(target) - k, -1)
        active = _center((counts.float() + .5).log()).expand_as(base)
        for mode, extra, _ in _variants(source, target, k, width, options, trial):
            yield mode, extra, dict(prior=base, prior_shift=base - active)

    for tag, logits, costs, details in experiment(view, ids, ledger, args, seed, variants, OUTPUTS):
        counts = torch.bincount(view.y[ids].long(), minlength=view.clf.n_classes_)
        yield tag, logits, costs, details | {"minimum_class": int(counts.min()), "active_counts": counts.tolist()}


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, _choose)


def main() -> None:
    """Check AUC and loss, especially rare-class log loss, at fixed support counts."""
    p = anchor.parser(RULES)
    p.set_defaults(selectors=list(RULES), modes=["gated"])
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "duplicates", "floor"))
    anchor.evaluate(args, tuple("gated_" + t for t in OUTPUTS), _outputs, files)


if __name__ == "__main__":
    main()
