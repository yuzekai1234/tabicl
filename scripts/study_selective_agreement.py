"""Do joint labels on repeated records provide information beyond truncated kNN?

    RUNNER=study_selective_agreement GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a106_exact \
        --profiles 1/4 1/2 --selectors guided --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a106_exact --summary st106_exact

Use only U, the omitted bank before calibration. A high agreement score
provides no valid label if the training row itself enters the support bank.
This is why K and P stay strictly separate in all variants.
"""

from __future__ import annotations

from collections.abc import Iterator
import argparse
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from study_selective_frequency import experiment, settings
from study_selective_order import select
from tabicl._model._anchor_agreement import agreement_features
from tabicl._model._anchor_frequency import input_group
from tabicl._model._anchor_groups import RankGroups


# ---- Hold K and all rank/neighborhood readout terms fixed
MODES = ("base", "axis", "match", "dual", "shuffle")
OUTPUTS = {"raw": (), "conditional": ("pool", "delta", "pair"),
           "exact": ("pool", "delta", "pair", "same"), "plus": ("pool", "delta", "pair", "same", "close")}


def _variants(
    source: RankGroups, target: Tensor, k: int, width: int, args: argparse.Namespace, seed: int,
) -> Iterator[tuple[str, Tensor | None, dict[str, Tensor]]]:
    axis = source.retrieve(target, k, width, "axis")

    def query(shuffle: bool) -> Tensor:
        return agreement_features(
            source.x, source.y, target, source.classes, seed, args.columns, args.bins, shuffle,
        )

    evidence = query(False)
    signal = dict(same1=evidence[k:, :, 0], same16=evidence[k:, :, 1], close=evidence[k:, :, 2])
    group = input_group(evidence, k, width)
    for mode in args.modes:
        if mode == "base":
            extra = None
        elif mode == "axis":
            extra = axis
        elif mode == "match":
            extra = group
        else:
            added = input_group(query(True), k, width) if mode == "shuffle" else group
            extra = torch.cat((axis, added), dim=2)
        yield mode, extra, signal


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    return experiment(view, ids, ledger, args, seed, _variants, OUTPUTS)


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, select)


def main() -> None:
    """Measure full equality sets separately from one-coordinate mismatches."""
    p = settings(MODES)
    p.add_argument("--columns", type=int, default=24, help="Use this many predictive features at most")
    p.add_argument("--bins", type=int, default=0, help="Use training quantiles before matching, zero for raw")
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "agreement"))
    methods = tuple(m + "_" + t for m in args.modes for t in OUTPUTS)
    anchor.evaluate(args, methods, _outputs, files)


if __name__ == "__main__":
    main()
