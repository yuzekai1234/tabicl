"""Fixed-order class marginalization for bitwise replay of the two-digit RARS decoder.

For a dedicated single-threaded inference process on A800:

    from _rars_value_fixed import fixed_codes
    from predict_rars_value import predict_rars
    with fixed_codes():
        result = predict_rars(train_x, train_y, query_x)

The original evaluation is archived separately. This implementation retains
the same FP32 likelihood and 12 updates and only fixes the order of summation
when several original classes belong to one native digit. It never updates
the backbone. The context manager is process-local, not thread safe.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import Iterator
from unittest.mock import patch

import torch
from torch import Tensor
from torch.nn import functional as F

import _rars_value_write as original
from _rars_value_write import Head, _contrast, _scale


# ---- Each bucket has at most ten classes in the current protocol
def marginal(head: Head, field: Tensor) -> Tensor:
    """Deterministic reduction of a [row, class, ...] tensor with a repeated digit index."""
    c = head.table.c
    if len(head.mapping) == c:
        return field.index_select(1, head.mapping.argsort())
    if not hasattr(head, "_fixed_indices"):
        head._fixed_indices = [torch.where(head.mapping == j)[0] for j in range(c)]
    return torch.stack([field.index_select(1, index).sum(1) for index in head._fixed_indices], 1)


def fixed_components(
    head: Head, target: Tensor, prob: Tensor, parts: Tensor, order: Tensor,
) -> tuple[Tensor, Tensor]:
    """Evaluate the original expression with two fixed-order class reductions."""
    width, label = head.table.c, head.mapping
    g = marginal(head, prob)
    weight = prob / g[:, label].clamp_min(1.e-9)
    m = marginal(head, parts * weight[..., None])
    m = m - m.mean(1, keepdim=True)
    pi = F.one_hot(label[target], width).float().mean(0)
    base = head.dictionary()
    ref = (g - pi) @ base
    lifted = (g.clamp_min(.0001).log() - pi.clamp_min(.0001).log()) @ base
    residual = _contrast(m - m.mean(-1, keepdim=True), base)
    return _scale(lifted, ref, order), _scale(residual, ref, order)


@contextmanager
def fixed_codes(*observers) -> Iterator[None]:
    """Restore every binding when leaving the isolated replay."""
    import _rars_value_predict
    import predict_rars_value

    with ExitStack() as stack:
        stack.enter_context(patch.object(Head, "project", marginal))
        for module in (original, _rars_value_predict, predict_rars_value, *observers):
            stack.enter_context(patch.object(module, "components", fixed_components))
        yield
