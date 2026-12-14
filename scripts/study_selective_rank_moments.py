"""Compare omitted-row moment features at the neural input and at the readout.

    RUNNER=study_selective_rank_moments GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a113_moments \
        --profiles 1/4 1/2 --selectors guided --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a113_moments --summary st113_moments

The conditional readout uses only the original support lookup, while the
additional output controls fit coefficients of each moment feature. Shuffled
controls change only the corresponding extra inputs, with the same anchors,
probes and readout covariates. No query participates in the moment fit.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from study_selective_frequency import experiment, settings
from study_selective_order import select
from tabicl._model._anchor_frequency import input_group
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_moments import BASES, MomentMemory


# ---- Share the calibration labels, not the extra inputs
MODES = ("axis", *BASES, *("null" + b for b in BASES))
TERMS = ("pool", "delta", "pair")
OUTPUTS = {"raw": (), "conditional": TERMS, "combined": (*TERMS, "signal")}
OUTPUTS.update({f"late{b}": (*TERMS, "signal" + b) for b in BASES})


def _variants(
    source: RankGroups, target: Tensor, k: int, width: int, args: argparse.Namespace, seed: int,
) -> Iterator[tuple[str, Tensor | None, dict[str, Tensor]]]:
    axis = source.retrieve(target, k, width, "axis")

    def retrieve(name: str) -> Tensor:
        bank = MomentMemory.fit(
            source.x, source.y, source.classes, seed, name.removeprefix("null"), args.width, args.bins,
            shuffle=name.startswith("null"),
        )
        return bank.retrieve(target)

    data = {b: retrieve(b) for b in BASES}
    signal = {f"signal{b}{i}": t[k:] for b in BASES for i, t in enumerate(data[b].unbind(-1))}
    for mode in args.modes:
        extra = axis
        if mode != "axis":
            values = data[mode] if mode in BASES else retrieve(mode)
            extra = torch.cat((axis, input_group(values, k, width)), dim=2)
        yield mode, extra, signal


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    return experiment(view, ids, ledger, args, seed, _variants, OUTPUTS)


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, select)


def main() -> None:
    """Use each disjoint-bank predictor as an input or as a readout term."""
    p = settings(MODES)
    p.add_argument("--width", type=int, default=384)
    p.add_argument("--bins", type=int, default=12)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "rank_moments"))
    methods = tuple(m + "_" + t for m in args.modes for t in OUTPUTS)
    anchor.evaluate(args, methods, _outputs, files)


if __name__ == "__main__":
    main()
