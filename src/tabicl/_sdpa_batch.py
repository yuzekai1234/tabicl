"""Bound the launch batch of CUDA SDPA without splitting any attention sequence."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


# The fused backend used for long, narrow tables rejects 65,536 separate rows.
# Only the flattened outer dimension is tiled. A row always sees all its keys.
MAX_CUDA_BATCH = 65535


def _sdpa_chunks(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask: Tensor | None,
    dropout_p: float,
    limit: int,
) -> Tensor:
    """Split independent flattened examples and their non-broadcast masks."""
    size = q.size(0)
    if (limit < 1 or any(t.ndim != 4 or t.size(0) not in (1, size)
                         for t in (q, k, v, attn_mask) if t is not None)):
        raise ValueError("Expected a valid cap and compatible flattened attention batches")

    def select(t: Tensor | None, start: int) -> Tensor | None:
        return t if t is None or t.size(0) == 1 else t[start:start + limit]

    return torch.cat([
        F.scaled_dot_product_attention(
            q[start:start + limit], select(k, start), select(v, start), select(attn_mask, start), dropout_p,
        )
        for start in range(0, size, limit)
    ])


def bounded_sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    attn_mask: Tensor | None = None,
    dropout_p: float = 0.,
) -> Tensor:
    """Apply SDPA to four-dimensional tensors, guarding CUDA's large-batch boundary."""
    if q.is_cuda and q.size(0) > MAX_CUDA_BATCH:
        return _sdpa_chunks(q, k, v, attn_mask, dropout_p, MAX_CUDA_BATCH)
    return F.scaled_dot_product_attention(q, k, v, attn_mask, dropout_p)
