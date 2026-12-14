"""Project static support rows into later query memories using only active trajectories.

For each requested layer, use a ridge map fitted between initial and current
states of the K updated supports. A row outside K never attends to anything.
It contributes keys/values for queries, without becoming part of the K-by-K
attention graph. All projected states are discarded immediately. The query
reads and pointwise projections still cost time and are counted separately.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from ._anchor_memory import _complement
from .kv_cache import KVCacheEntry
from .layers import MultiheadAttentionBlock
from .learning import ICLearning


# ---- Fit active-to-inactive interpolation without an omitted-by-active matrix
@dataclass
class ActiveTrace:
    """A fitted dual basis whose width is the original row embedding dimension."""

    left: Tensor
    right: Tensor
    source: Tensor
    other: Tensor

    @classmethod
    @torch.no_grad()
    def fit(cls, bank: Tensor, ids: Tensor, ridge: float = .01) -> ActiveTrace:
        """Solve a width by width system once, with labels already embedded."""
        if (bank.ndim != 2 or ids.ndim != 1 or not 0 < len(ids) < len(bank) or ridge <= 0
                or len(ids.unique()) != len(ids) or (ids < 0).any() or (ids >= len(bank)).any()):
            raise ValueError("Require a distinct strict subset and a positive penalty")
        with torch.autocast(bank.device.type, enabled=False):
            omitted = _complement(ids[None], len(bank))[0]
            z = F.layer_norm(bank.float(), (bank.size(1),))
            z = z - z[ids].mean(0)
            active = z[ids]
            gram = active.T @ active
            gram.diagonal().add_(len(ids) * ridge)
            right = torch.linalg.solve_ex(gram, active.T).result
            return cls(z[omitted], right, bank[ids], bank[omitted])

    def transfer(self, target: Tensor) -> Tensor:
        """Interpolate a tensor using the same initial support design matrix."""
        if target.ndim != 2 or len(target) != len(self.source):
            raise ValueError("Target must have one row per active support")
        with torch.autocast(target.device.type, enabled=False):
            mu = target.float().mean(0)
            return self.left @ (self.right @ (target.float() - mu)) + mu

    def estimate(self, hidden: Tensor, mode: str) -> Tensor:
        """Recover a fresh estimate. Never use the previous estimate as an input."""
        if hidden.shape != self.source.shape:
            raise ValueError("Unaligned active trajectories")
        with torch.autocast(hidden.device.type, enabled=False):
            if mode == "stale":
                return self.other
            if mode == "direct":
                return self.transfer(hidden).to(hidden.dtype)
            delta = hidden.float() - self.source.float()
            if mode == "offset":
                change = delta.mean(0)
            elif mode == "residual":
                change = self.transfer(delta)
            else:
                raise ValueError("Unknown memory projection")
            return (self.other.float() + change).to(hidden.dtype)


def _project(block: MultiheadAttentionBlock, estimates: Tensor) -> tuple[Tensor, Tensor]:
    """Pointwise query memory, with no self-attention or feed-forward residual for omitted rows."""
    h = block.norm1(estimates) if block.norm_first else estimates
    attn = block.attn
    d, heads = h.size(1), attn.num_heads
    bias = attn.in_proj_bias
    kv = F.linear(h, attn.in_proj_weight[d:], None if bias is None else bias[d:])
    return tuple(t[None].transpose(1, 2) for t in kv.view(len(h), 2, heads, d // heads).unbind(1))


# ---- Split support and query execution only in selected blocks
@torch.no_grad()
def projected_logits(
    predictor: ICLearning,
    bank: Tensor,
    ids: Tensor,
    query: Tensor,
    classes: int,
    layers: tuple[int, ...],
    mode: str = "residual",
    ridge: float = .01,
) -> Tensor:
    """Run one context with additional query keys in a specified set of zero-based layers.

    Parameters
    ----------
    bank : Tensor
        Shape (1, N, D), exact initial support representations with labels.
    ids : Tensor
        Sorted K active positions. No inactive row participates in support attention.
    query : Tensor
        Shape (1, Q, D), ordinary independent encoded query rows.
    layers : tuple of int
        Indices of blocks that read the extended query memory. Query attention
        covers N rows there and K elsewhere. All support attention is K by K.
    mode : str
        "stale", "offset", "direct" or "residual". Use "split" for a matched
        execution control that never extends the query memory.
    """
    head = predictor
    depth = len(head.tf_icl.blocks)
    if (head.training or bank.ndim != 3 or bank.size(0) != 1 or query.ndim != 3 or query.size(0) != 1
            or bank.size(-1) != query.size(-1) or len(set(layers)) != len(layers)
            or not all(0 <= i < depth for i in layers) or not 2 <= classes <= head.max_classes):
        raise ValueError("Invalid single-view projection")
    k = len(ids)
    trace = ActiveTrace.fit(bank[0], ids, ridge) if layers and mode != "split" else None
    active = bank[:, ids]
    for i, block in enumerate(head.tf_icl.blocks):
        if i not in layers:
            hidden = block(torch.cat((active, query), dim=1), train_size=k)
            active, query = hidden[:, :k], hidden[:, k:]
            continue
        result, key, value = block(active, train_size=k, need_kv=True)
        if trace is not None:
            other = trace.estimate(active[0], mode)
            add_key, add_value = _project(block, other)
            key = torch.cat((key, add_key), 2)
            value = torch.cat((value, add_value), 2)
        query = block(query, cached_kv=KVCacheEntry(key=key, value=value))
        active = result
    raw = head.decoder(head.ln(query) if head.norm_first else query)
    return raw[..., :classes].float()
