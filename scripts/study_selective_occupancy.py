"""Route omitted support statistics into real rows vs an identical late readout.

    RUNNER=study_selective_occupancy GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a122_occupancy \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor2048 --balance_jobs
    python scripts/study_selective_anchor.py --name a122_occupancy --summary st122_occupancy

The U bank is disjoint from K and P. The label shuffle affects only
the added input, leaving the reference calibration information fixed.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from study_selective_allocation import RULES, _choose
from study_selective_duplicates import _variants
from study_selective_frequency import experiment
from tabicl._model._anchor_frequency import input_group
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_occupancy import MomentMemory


# ---- Hold ordered and duplicate evidence fixed
MODES = ("base", "marginal", "main", "joint", "all", "shuffle")
TERMS = ("pool", "delta", "pair")
OUTPUTS = {"raw": (), "conditional": TERMS, "linear": (*TERMS, "linear"), "plus": (*TERMS, "linear", "joint")}


def _inputs(
    source: RankGroups, target: Tensor, k: int, width: int, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    (_, extra, _), = _variants(source, target, k, width, args, seed)

    def bank(shuffle: bool) -> Tensor:
        return MomentMemory.fit(
            source.x, source.y, source.classes, seed, args.bins, args.pairs, shuffle,
        ).retrieve(target)

    signal = bank(False)
    evidence = dict(linear0=signal[k:, :, 0], linear1=signal[k:, :, 1], joint=signal[k:, :, 2])
    for mode in args.channels:
        if mode == "base":
            yield mode, extra, evidence
            continue
        data = bank(True) if mode == "shuffle" else signal
        if mode not in ("all", "shuffle"):
            idx = ("marginal", "main", "joint").index(mode)
            data = data[:, :, idx:idx + 1]
        group = input_group(data, k, width)
        yield mode, torch.cat((extra, group), 2), evidence


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    return experiment(view, ids, ledger, args, seed, _inputs, OUTPUTS)


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, _choose)


def main() -> None:
    """Compare the label information in U with the same basis but scrambled assignments."""
    p = anchor.parser(RULES)
    p.set_defaults(selectors=["floor2048"], modes=["gated"], base="guided")
    p.add_argument("--channels", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    p.add_argument("--bins", type=int, default=16)
    p.add_argument("--pairs", type=int, default=512)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "duplicates", "floor", "allocation", "occupancy"))
    anchor.evaluate(args, tuple(m + "_" + t for m in args.channels for t in OUTPUTS), _outputs, files)


if __name__ == "__main__":
    main()
