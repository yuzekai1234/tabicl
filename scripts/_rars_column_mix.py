"""Shared scoring grid for preprocessed-feature controls.

Called by study_rars_column_grid.py and study_rars_column_formal.py.
All heads for all candidates are computed before any target label is read.
"""

from __future__ import annotations

from collections.abc import Iterator

from torch import Tensor


INPUTS = ("native", "forecast", "odds", "field")
GRID = tuple(range(0, 101, 5))
MODES = ("plain", "injected")
METHODS = tuple(f"{name}_{mode}" for name in INPUTS for mode in MODES)


def scores(
    heads: list,
    terms: list[Tensor],
    direct: Tensor,
) -> Iterator[tuple[int, Tensor]]:
    """Enumerate the two endpoint interventions and the unchanged mixed decoder."""
    from _rars_latin import soft

    if len(heads) != len(terms) or not 1 <= len(heads) <= 2:
        raise ValueError("Every coded view must be present")
    for w in GRID:
        if w == 0:
            yield w, sum(s[:, h.mapping] for h, s in zip(heads, terms, strict=True))
        elif w == 100:
            yield w, direct
        else:
            yield w, soft(heads, terms, direct, w/100.)


def select(loss: dict[int, float]) -> int:
    """Resolve exact ties toward the original choice and then the lower coefficient."""
    import math

    if set(loss) != set(GRID) or any(not math.isfinite(x) for x in loss.values()):
        raise ValueError("Require every candidate and a finite log-loss")
    return min(GRID, key=lambda w: (loss[w], abs(w-60), w))
