"""Counterfactual source lengths at fixed keys, for A800 training-split studies.

Use via study_rars_evidence_length.py and study_rars_reg_evidence_length.py.
Only the second argument of existing QASSMaxMLP calls changes.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
import math
from typing import Iterator

import torch
from torch import Tensor


# ---- Length is an input to the frozen function, separate from the actual attention shape
MAIN = ("full_at_k", "skill", "inverse", "both", "first_at_k")
MODES = ("native", "size", "four", "full", "full_at_k", "first_at_k", "skill", "inverse",
         "half", "negative", "maximal", "column", "both", "early", "late")


@dataclass(frozen=True)
class Lengths:
    """One immutable setting. Physical keys can only change on the source side of the column module."""

    mode: str
    data: str
    k: int
    n: int
    source: tuple[int, ...]
    column: tuple[int, ...]
    icl: tuple[int, ...]
    skill: float

    def counts(self) -> dict:
        """Save all physical and reported lengths."""
        return asdict(self)


def skill(y: Tensor, prediction: Tensor) -> float:
    """Squared-error skill of cross-fitted measurements on the selected rows only."""
    if y.shape != prediction.shape or y.ndim not in (1, 2) or y.size(0) < 2:
        raise ValueError("Expected paired observations")
    truth = y.double()
    loss = (truth-prediction.double()).square().sum()
    spread = (truth-truth.mean(0)).square().sum()
    if not torch.isfinite(loss+spread):
        raise ValueError("Nonfinite support prediction")
    return float((1.-loss/spread).clamp(0., 1.)) if spread > 0. else 0.


def plan(mode: str, n: int, k: int, coefficient: float) -> Lengths:
    """Resolve the physical sizes and the predeclared length controls."""
    if mode not in MODES or k != (n+3)//4 or k < 2 or not 0. <= coefficient <= 1.:
        raise ValueError("Invalid length intervention")
    data = {"full_at_k": "all", "full": "all", "first_at_k": "first"}.get(mode, "native")
    actual = {"all": (n,)*3, "first": (n, k, k)}.get(data, (k,)*3)

    def restore(value: float) -> int:
        return max(1, round(k*math.pow(n/k, value)))

    extended = restore(coefficient)
    col = {"size": n, "full": n, "four": 4*k, "column": extended, "both": extended}.get(mode, k)
    length = {"skill": extended, "inverse": restore(-coefficient), "both": extended,
              "half": restore(.5), "negative": restore(-.5), "maximal": n}.get(mode, k)
    first = extended if mode == "early" else length
    last = extended if mode == "late" else length
    return Lengths(mode, data, k, n, actual, (col,)*3, (first,)*6+(last,)*6, coefficient)


# ---- Never edit attention weights or cache state. Check coverage also on ordinary calls.
@contextmanager
def report_size(model: torch.nn.Module, setting: Lengths, column: bool) -> Iterator[None]:
    """Require a size input on every source attention module. Restore hooks even on error."""
    if column:
        heads = [b.multihead_attn1.attn for b in model.col_embedder.tf_col.blocks]
        physical, reported = setting.source, setting.column
    else:
        heads = [b.attn for b in model.icl_predictor.tf_icl.blocks]
        physical, reported = (setting.k,)*12, setting.icl
    calls = [0]*len(heads)

    def adjust(i: int):
        def hook(module: torch.nn.Module, inputs: tuple) -> tuple:
            q, n = inputs
            if n != physical[i]:
                raise ValueError(("Mismatched bank", column, i, n, physical[i]))
            calls[i] += 1
            return q, reported[i]
        return hook

    with ExitStack() as stack:
        if len(heads) != len(reported) or any(h.ssmax_layer is None for h in heads):
            raise ValueError("Expected length-conditioned attention")
        for i, h in enumerate(heads):
            stack.callback(h.ssmax_layer.register_forward_pre_hook(adjust(i)).remove)
        yield
    if not calls or min(calls) <= 0 or len(set(calls)) != 1:
        raise ValueError(("Missing scale calls", calls))
