"""Separate importance correction at the input, deep attention and output.

    RUNNER=study_selective_prior GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a120_prior \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor2048 --balance_jobs
    python scripts/study_selective_anchor.py --name a120_prior --summary st120_prior

Keep the same IDs and reserve the same calibration rows. Only class
prevalence is matched. Unlike exact runs, the original attention cannot
in general be recovered by reweighting distinct samples of a class.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

from torch import Tensor

import study_selective_anchor as anchor
from study_selective_allocation import RULES, _choose
from study_selective_duplicates import _variants
from study_selective_frequency import experiment
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_order import reserve
from tabicl._model._anchor_prior import PriorMass
from tabicl._model.tabicl import TabICL


# ---- Same input features, disjoint support counts and posterior calibration
MODES = ("plain", "column", "deep", "both", "halfcol", "half", "shuffled", "long", "length")
TERMS = ("pool", "delta", "pair")
OUTPUTS = {"raw": (), "conditional": TERMS, "adjust": (*TERMS, "prior")}


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    probes = reserve(len(view.y), len(ids), seed, args.limit, ids.device)
    weights = PriorMass.fit(view.y, ids, probes, view.clf.n_classes_)

    def variants(
        source: RankGroups, target: Tensor, k: int, width: int, options: argparse.Namespace, trial: int,
    ) -> Iterator[tuple]:
        (_, extra, _), = _variants(source, target, k, width, options, trial)
        prior = weights.prior.expand(len(target) - k, -1)
        features = dict(prior=prior, prior_shift=weights.shift.expand_as(prior))
        for mode in args.corrections:
            yield mode, extra, features

    def backbone(mode: str) -> TabICL:
        return weights.apply(view.clf.model_, mode, seed)

    for tag, logits, costs, details in experiment(
        view, ids, ledger, args, seed, variants, OUTPUTS, backbone=backbone,
    ):
        details.update(min_mass=float(weights.weights.min()), max_mass=float(weights.weights.max()))
        yield tag, logits, costs, details
        if tag.endswith("_raw"):
            yield tag.removesuffix("_raw") + "_offset", logits + weights.shift, costs, details


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, _choose)


def main() -> None:
    """Measure preservation of class proportions and explicitly control for the longer source."""
    p = anchor.parser(RULES)
    p.set_defaults(selectors=["floor2048"], modes=["gated"], base="guided")
    p.add_argument("--corrections", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "duplicates", "floor", "allocation", "prior"))
    methods = tuple(f"{m}_{t}" for m in args.corrections for t in (*OUTPUTS, "offset"))
    anchor.evaluate(args, methods, _outputs, files)


if __name__ == "__main__":
    main()
