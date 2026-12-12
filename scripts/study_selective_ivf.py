"""Use a disjoint inverted index as input to a single deep context.

    RUNNER=study_selective_ivf GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a107_ivf \
        --profiles 1/4 1/2 --selectors guided --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a107_ivf --summary st107_ivf

One shallow index on U retrieves at most a few lists for each K, P or Q row.
It produces extra label groups, never additional deep contexts. The optional
exhaustive reference for input features is limited to capped support sizes.
All conditional output controls retain the same full retrieval as before.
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
from tabicl._model._anchor_ivf import InvertedBank, neighbor_groups
from tabicl._model._metric import MetricMemory
from tabicl._model._routed_search import nearest_keys, score_cells


# ---- Match shallow neighbors in the omitted bank
MODES = ("base", "axis", "ivf", "dual", "shuffle", "uniform", "exhaustive")
OUTPUTS = {"raw": (), "only": ("signal",), "conditional": ("pool", "delta", "pair"),
           "plus": ("pool", "delta", "pair", "signal")}


def _variants(
    source: RankGroups, target: Tensor, k: int, width: int, args: argparse.Namespace, seed: int,
) -> Iterator[tuple[str, Tensor | None, dict[str, Tensor]]]:
    axis = source.retrieve(target, k, width, "axis")
    x, y, c = source.x, source.y, source.classes
    metric = MetricMemory.fit(x, y, c, seed, args.adapt)
    index = InvertedBank.build(metric, seed, args.list_size)
    near = index.search(target, probes=args.scan)
    evidence = neighbor_groups(near, y, c)
    group = input_group(evidence, k, width)
    signal = {f"signal{i}": val[k:] for i, val in enumerate(evidence.unbind(2))}
    for mode in args.modes:
        if mode == "base":
            extra = None
        elif mode == "axis":
            extra = axis
        elif mode == "ivf":
            extra = group
        else:
            added = group
            if mode == "shuffle":
                gen = torch.Generator(device=x.device).manual_seed(seed + 62)
                shuffled = y[torch.randperm(len(x), generator=gen, device=x.device)]
                added = input_group(neighbor_groups(near, shuffled, c), k, width)
            elif mode == "uniform":
                raw = MetricMemory.fit(x, y, c, seed, 0)
                other = InvertedBank.build(raw, seed, args.list_size).search(target, probes=args.scan)
                added = input_group(neighbor_groups(other, y, c), k, width)
            elif mode == "exhaustive":
                z = ((target.float() - metric.mean) / metric.scale).clamp(-6, 6)
                cells = min(score_cells(z), len(x) * max(1, len(z) // 2))
                other = nearest_keys(metric.bank, z, 64, cells, precision=metric.precision)
                added = input_group(neighbor_groups(other, y, c), k, width)
            elif mode != "dual":
                raise ValueError("Unknown retrieval mode")
            extra = torch.cat((axis, added), dim=2)
        yield mode, extra, signal


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    return experiment(view, ids, ledger, args, seed, _variants, OUTPUTS)


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, select)


def main() -> None:
    """Control the number of shallow distance evaluations and records per list."""
    p = settings(MODES)
    p.set_defaults(modes=list(MODES[:-1]))
    p.add_argument("--list_size", type=int, default=128)
    p.add_argument("--scan", type=int, default=6)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    if "exhaustive" in args.modes and not 0 < args.max_train <= 32768:
        p.error("The expensive input control is for the capped comparison")
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "ivf"))
    methods = tuple(m + "_" + t for m in args.modes for t in OUTPUTS)
    anchor.evaluate(args, methods, _outputs, files)


if __name__ == "__main__":
    main()
