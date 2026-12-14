"""Measure whether residual-based addresses on U carry information to real rows.

    RUNNER=study_selective_boost GPUS=3,4,5,6,7 bash scripts/study_selective.sh a134_boost \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor2048 --balance_jobs
    python scripts/study_selective_anchor.py --name a134_boost --summary st134_boost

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
from tabicl._model._anchor_boost import ResidualTables
from tabicl._model._anchor_frequency import input_group
from tabicl._model._anchor_groups import RankGroups


# ---- Hold ordered and duplicate evidence fixed
MODES = ("base", "guided", "shuffle", "alone")
TERMS = ("pool", "delta", "pair")
OUTPUTS = {"raw": (), "conditional": TERMS, "signal": ("signal",), "plus": (*TERMS, "signal")}


def _inputs(
    source: RankGroups, target: Tensor, k: int, width: int, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    (_, extra, _), = _variants(source, target, k, width, args, seed)

    def bank(shuffle: bool = False) -> Tensor:
        return ResidualTables.fit(
            source.x, source.y, source.classes, seed, tuple(args.stages), args.depth, args.bins,
            args.candidates, args.sample, args.ridge, args.rate, shuffle=shuffle,
        ).retrieve(target)

    signal = bank()
    evidence = {f"signal{j}": t for j, t in enumerate(signal[k:].unbind(-1))}
    for mode in args.channels:
        if mode == "base":
            yield mode, extra, evidence
            continue
        data = signal
        if mode == "shuffle":
            data = bank(shuffle=True)
        group = input_group(data, k, width)
        inputs = group if mode == "alone" else torch.cat((extra, group), 2)
        yield mode, inputs, evidence


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    return experiment(view, ids, ledger, args, seed, _inputs, OUTPUTS)


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, _choose)


def main() -> None:
    """Compare the label information in U with a bank refitted on shuffled U labels."""
    p = anchor.parser(RULES)
    p.set_defaults(selectors=["floor2048"], modes=["gated"], base="guided")
    p.add_argument("--channels", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    p.add_argument("--representation", choices=["linear", "hybrid"], default="hybrid")
    p.add_argument("--stages", nargs="+", type=int, default=[4, 12, 32])
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--bins", type=int, default=32)
    p.add_argument("--rate", type=float, default=.35)
    p.add_argument("--ridge", type=float, default=3.)
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--sample", type=int, default=8192)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "duplicates", "floor", "allocation", "boost"))
    anchor.evaluate(args, tuple(m + "_" + t for m in args.channels for t in OUTPUTS), _outputs, files)


if __name__ == "__main__":
    main()
