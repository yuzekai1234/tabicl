"""Separate exact duplicates, one-mismatch shells, sample mass and class labels.

    RUNNER=study_selective_duplicates GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a110_dup \
        --profiles 1/4 1/2 --selectors guided --sample_seeds 17 71 209 312 873 --balance_jobs
    python scripts/study_selective_anchor.py --name a110_dup --summary st110_dup

All features and post-hoc signals use the same U excluding K and P. The
reference input contains the ordered group from the same U. The shell
ablation is limited to tables with at most 24 original coordinates.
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
from tabicl._model._anchor_agreement import agreement_counts
from tabicl._model._anchor_equality import EqualRows, equality_group
from tabicl._model._anchor_frequency import input_group
from tabicl._model._anchor_groups import RankGroups


# ---- Use counts for every identical row, with no nearest-neighbor cutoff
MODES = ("axis", "dual", "shell", "label", "density", "mass", "binary", "shuffle", "gated")
OUTPUTS = {"raw": (), "conditional": ("pool", "delta", "pair"),
           "plus": ("pool", "delta", "pair", "signal")}


def _variants(
    source: RankGroups, target: Tensor, k: int, width: int, args: argparse.Namespace, seed: int,
) -> Iterator[tuple[str, Tensor | None, dict[str, Tensor]]]:
    axis = source.retrieve(target, k, width, "axis")
    x, y, c = source.x, source.y, source.classes
    table = EqualRows.build(x, y, c, seed)
    counts = table.counts(target)
    label = equality_group(counts, "label")
    signal = dict(signal1=label[k:, :, 0], signal16=label[k:, :, 1])
    one = counts
    if x.size(1) <= 24 and set(args.modes) & {"dual", "shell"}:
        exact, one = agreement_counts(x, y, target, c)
        if not torch.equal(counts, exact):
            raise ValueError("Fingerprint and rank dictionaries disagree")
    for mode in args.modes:
        if mode == "axis" or mode == "gated" and table.repeated < .01:
            extra = axis
        else:
            if mode == "dual":
                data = label.clone()
                data[:, :, 2] = equality_group(one, "label")[:, :, 2]
            elif mode == "shell":
                data = equality_group(one - counts, "label")
            elif mode == "shuffle":
                mixed = EqualRows.build(x, y, c, seed, True).counts(target)
                data = equality_group(mixed, "mass")
            else:
                data = equality_group(counts, "mass" if mode == "gated" else mode)
            extra = torch.cat((axis, input_group(data, k, width)), dim=2)
        yield mode, extra, signal


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    return experiment(view, ids, ledger, args, seed, _variants, OUTPUTS)


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, select)


def main() -> None:
    """Check complete class counts against density and an independent label permutation."""
    args = settings(MODES).parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "duplicates"))
    methods = tuple(m + "_" + t for m in args.modes for t in OUTPUTS)
    anchor.evaluate(args, methods, _outputs, files)


if __name__ == "__main__":
    main()
