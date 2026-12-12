"""Bounded support-to-support updates with global query attention.

Compute control for selective reasoning. Each support remains active here, with
at most K keys per support per layer. Queries retain all N memory slots.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .kv_cache import KVCacheEntry
from .learning import ICLearning
from ._pages import _bisect


def _flatten_kv(projected: Tensor, batch: int, n: int) -> Tensor:
    """Flatten panel projections, excluding the last panel's repeated rows."""
    _, heads, _, width = projected.shape
    return projected.transpose(1, 2).reshape(batch, -1, heads, width)[:, :n].transpose(1, 2)


def panel_logits(
    predictor: ICLearning,
    support: Tensor,
    query: Tensor,
    k: int,
    seed: int,
    mode: str,
    keys: Tensor | None = None,
) -> Tensor:
    """Limit each labeled row to a panel while exposing all keys once to every query.

    Parameters
    ----------
    support : Tensor of shape (B, N, D)
        Labeled support embeddings. All tables in a batch have the same size.
    query : Tensor of shape (B, Q, D)
        Unlabeled query embeddings.
    k : int
        Maximum support fan-in. A short last panel is filled from the first.
    seed : int
        Seed for ordering, independent of any query.
    mode : {"panel", "shuffle", "local_panel", "hybrid_panel"}
        Random once, random each layer, local once, or alternating local and random.
    keys : Tensor of shape (B, N, D), optional
        Retrieval geometry for local panels.
    """
    batch, n, dim = support.shape
    if not 1 <= k <= n or mode not in ("panel", "shuffle", "local_panel", "hybrid_panel"):
        raise ValueError("Invalid panel size or mode")
    g = torch.Generator(device=query.device).manual_seed(seed)
    pad = (-n) % k
    index = torch.arange(n, device=query.device)
    if mode in ("local_panel", "hybrid_panel"):
        if keys is None:
            raise ValueError("Local panels require support keys")
        with torch.no_grad(), torch.autocast(device_type=query.device.type, enabled=False):
            depth = math.ceil(math.log2(n / k))
            order = torch.stack([_bisect(F.normalize(x.float(), dim=-1), depth, seed) for x in keys])
        support = support.gather(1, order[..., None].expand(-1, -1, dim))
    else:
        support = support[:, torch.randperm(n, device=query.device, generator=g)]

    blocks = predictor.tf_icl.blocks
    for i, block in enumerate(blocks):
        if i + 1 == len(blocks):
            query = block(query, k=support, v=support)
            break
        restore = None
        if i and (mode == "shuffle" or (mode == "hybrid_panel" and i % 2)):
            perm = torch.randperm(n, device=query.device, generator=g)
            support = support[:, perm]
            if mode == "hybrid_panel":
                restore = torch.empty_like(perm).scatter_(0, perm, index)
        padded = torch.cat((support, support[:, :pad]), dim=1) if pad else support
        hidden, key, value = block(padded.reshape(-1, k, dim), need_kv=True)
        kv = KVCacheEntry(key=_flatten_kv(key, batch, n), value=_flatten_kv(value, batch, n))
        query = block(query, cached_kv=kv)
        support = hidden.reshape(batch, n + pad, dim)[:, :n]
        if restore is not None:
            support = support[:, restore]
    if predictor.norm_first:
        query = predictor.ln(query)
    return predictor.decoder(query).float()
