"""Use real column and class permutations in single-view accounting.

    RUNNER=study_selective_permutation GPUS=1,2,3 bash scripts/study_selective.sh a129_c131 \
        --profiles 1/4 1/8 --sample_seeds 17 71 209 --balance_jobs --column_seed 131
    python scripts/study_selective_fair.py --name a129_c131 --summary st129_c131

TabICL's ordinary one-view preprocessing uses the identity feature shuffle
regardless of its seed. Permute **after** fitting that canonical transform.
Keep active and calibration IDs unchanged. Refit shallow evidence in the
permuted coordinates and permute the full teacher identically. These are
stress tests on existing development rows, never independent datasets.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_evidence as setup
import study_selective_fair as fair


# ---- Independent permutations and inverse label decoding
def _permute(
    x: Tensor, y: Tensor, order: np.ndarray, column_seed: int | None, class_seed: int | None,
) -> tuple[Tensor, Tensor, np.ndarray]:
    if column_seed is not None:
        columns = np.random.default_rng(column_seed).permutation(x.size(1))
        if np.array_equal(columns, np.arange(x.size(1))) and len(columns) > 1:
            columns = np.roll(columns, 1)
        x = x.index_select(1, torch.as_tensor(columns, device=x.device))
    if class_seed is not None:
        classes = np.random.default_rng(class_seed).permutation(len(order))
        if np.array_equal(classes, np.arange(len(order))):
            classes = np.roll(classes, 1)
        y = torch.as_tensor(classes, device=x.device)[y.long()].to(y.dtype)
        order = classes[order]
    return x, y, order


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    canonical = []

    def transform(batch: tuple, seed: int, amp: bool) -> tuple:
        clf, x, y, order = setup._features(batch, seed, amp)
        canonical.extend((x[:len(y)], y))
        return clf, *_permute(x, y, order, args.column_seed, args.class_seed)

    def select(x: Tensor, y: Tensor, c: int, k: int, seed: int, limit: int, rule: str) -> tuple[Tensor, Tensor]:
        if len(canonical) != 2:
            raise ValueError("The canonical anchor table is not available")
        return attribution._plan(*canonical, c, k, seed, limit, rule)

    return fair._outputs(args, batch, trials, attribution._methods, select, transform)


def main() -> None:
    """Retain exactly one context for each model and score the same permutation for every control."""
    p = anchor.parser(("floor",))
    p.set_defaults(selectors=["floor"], representation="hybrid", adapt=16, penalty=24.)
    p.add_argument("--column_seed", type=int)
    p.add_argument("--class_seed", type=int)
    p.add_argument("--limit", type=int, default=4096)
    args = p.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    if args.column_seed is None and args.class_seed is None:
        p.error("Choose an explicit column or class permutation")
    files = (Path(__file__), Path(fair.__file__), Path(attribution.__file__))
    anchor.evaluate(args, attribution.MODES, _outputs, files)


if __name__ == "__main__":
    main()
