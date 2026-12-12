"""Selective classification on frozen TabICL row representations.

Support rows have two roles. The label-aware encoder reads the whole table and
provides retrieval keys. A smaller context carries additional ICL label embeddings.
No operation here receives query labels. Research API, one table/view at a time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .learning import ICLearning
from .tabicl import TabICL


@dataclass
class RowMemory:
    """Full support keys, labeled ICL inputs and unlabeled queries for one view.

    Parameters
    ----------
    keys : Tensor of shape (N, D)
        Encoder output before the second label injection.
    support : Tensor of shape (N, D)
        ICL inputs, with the second label embedding already added.
    query : Tensor of shape (Q, D)
        Unlabeled row embeddings.
    labels : Tensor of shape (N,)
        Contiguous class indices in the view's label order.
    n_classes : int
        Width of the original class vocabulary. Never infer it from neighbors.
    """

    keys: Tensor
    support: Tensor
    query: Tensor
    labels: Tensor
    n_classes: int

    @classmethod
    def encode(cls, model: TabICL, x: Tensor, y: Tensor, config, n_classes: int) -> RowMemory:
        """Encode support then queries with training-only column attention."""
        if model.training or x.ndim != 2 or y.ndim != 1 or not 0 < len(y) < len(x):
            raise ValueError("Expected an eval model and one nonempty support/query table.")
        if not 2 <= n_classes <= model.max_classes:
            raise ValueError("Selective classification requires a native 2..max_classes task.")
        columns = model.col_embedder(
            x[None], y_train=y[None], embed_with_test=False, mgr_config=config.COL_CONFIG
        )
        rows = model.row_interactor(columns, mgr_config=config.ROW_CONFIG)[0].to(x.device)
        keys, query = rows[: len(y)], rows[len(y) :]
        # Match the ICL manager's autocast during label projection as well as attention.
        with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
            support = model.icl_predictor.prepare_repr_cache(keys.clone()[None], y[None])[0]
        return cls(keys, support, query, y.long(), n_classes)


def stratified_indices(labels: Tensor, k: int, seed: int) -> Tensor:
    """Sample without replacement in proportion to class counts, keeping all classes if possible."""
    if not 1 <= k <= len(labels):
        raise ValueError("Require 1 <= k <= support size.")
    y = labels.cpu().numpy()
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(y, return_counts=True)
    quota = k * counts / len(y)
    take = np.maximum(int(k >= len(unique)), np.floor(quota).astype(int))
    while take.sum() > k:
        take[np.argmax(np.where(take > 1, take - quota, -np.inf))] -= 1
    while take.sum() < k:
        take[np.argmax(np.where(take < counts, quota - take, -np.inf))] += 1
    rows = np.concatenate([rng.choice(np.flatnonzero(y == c), size=t, replace=False) for c, t in zip(unique, take)])
    return torch.as_tensor(np.sort(rows), device=labels.device)


def read_context(predictor: ICLearning, support: Tensor, query: Tensor, n_classes: int) -> Tensor:
    """Return raw query logits for a batch of equally sized contexts with labels already injected."""
    k = support.shape[1]
    states = predictor.tf_icl(torch.cat((support, query), dim=1), train_size=k)[:, k:]
    if predictor.norm_first:
        states = predictor.ln(states)
    return predictor.decoder(states)[..., :n_classes].float()


def read_neighbors(
    predictor: ICLearning,
    memory: RowMemory,
    indices: Tensor,
    batch_tokens: int,
) -> Tensor:
    """Read per-query contexts, limiting replicated tokens in a single forward pass."""
    k = indices.size(1)
    batch = max(1, batch_tokens // (k + 1))
    parts = []
    for ids, q in zip(indices.split(batch), memory.query.split(batch)):
        outputs = read_context(predictor, memory.support[ids], q[:, None, :], memory.n_classes)
        parts.append(outputs[:, 0])
    return torch.cat(parts)


def cosine_neighbors(keys: Tensor, query: Tensor, k: int) -> Tensor:
    """Retrieve per-query neighbors without materializing unbounded Q × N scores."""
    with torch.autocast(device_type=keys.device.type, enabled=False):
        targets = F.normalize(keys.float(), dim=-1).T
        chunk = max(1, 2**23 // len(keys))
        return torch.cat(
            [(F.normalize(q.float(), dim=-1) @ targets).topk(k, sorted=False).indices for q in query.split(chunk)]
        )


def predict_rows(
    predictor: ICLearning,
    memory: RowMemory,
    method: str,
    k: int,
    seed: int,
    batch_tokens: int = 32768,
) -> Tensor:
    """Dispatch matched full, shared and query-dependent contexts for one encoder view."""
    if k < 1 or batch_tokens < 1:
        raise ValueError("k and batch_tokens must be positive.")
    if method == "full" or k >= len(memory.support):
        return read_context(predictor, memory.support[None], memory.query[None], memory.n_classes)[0]
    if method == "shared":
        idx = stratified_indices(memory.labels, k, seed)
        return read_context(predictor, memory.support[idx][None], memory.query[None], memory.n_classes)[0]
    if method in ("cosine", "baked"):
        keys = memory.keys if method == "cosine" else memory.support
        idx = cosine_neighbors(keys, memory.query, k)
        return read_neighbors(predictor, memory, idx, batch_tokens)
    raise ValueError(f"Unknown method {method!r}")
