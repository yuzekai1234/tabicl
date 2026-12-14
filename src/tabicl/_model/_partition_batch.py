"""Batch independent support contexts without sharing target-aware column statistics."""

from __future__ import annotations

import torch
from torch import Tensor

from ._partition import Partition, route_mass
from ._selective import read_context
from ._tiled_context import tiled_logits
from .inference_config import InferenceConfig
from .tabicl import TabICL


# ---- Per-context encoder
@torch.no_grad()
def _batch(
    model: TabICL, x: Tensor, y: Tensor, config: InferenceConfig, classes: int,
) -> Tensor:
    k = y.size(1)
    # Different rows imply different column statistics. Never pass the
    # feature-shuffle hint used by a standard same-table ensemble.
    columns = model.col_embedder(
        x, y_train=y, embed_with_test=False, feature_shuffles=None, mgr_config=config.COL_CONFIG,
    )
    if config.COL_CONFIG.use_amp and not config.ROW_CONFIG.use_amp:
        columns = columns.float()
    rows = model.row_interactor(columns, mgr_config=config.ROW_CONFIG).to(x.device)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        support = model.icl_predictor.prepare_repr_cache(rows[:, :k].clone(), y)
        return read_context(model.icl_predictor, support, rows[:, k:], classes)


# ---- Scheduling
@torch.no_grad()
def packed_prediction(
    model: TabICL,
    plan: Partition,
    train: Tensor,
    labels: Tensor,
    query: Tensor,
    config: InferenceConfig,
    classes: int,
    policy: str,
    max_batch: int,
    cell_budget: int = 1 << 20,
    encoder: str = "standard",
) -> tuple[Tensor, Tensor, int]:
    """Batch several K-row contexts, bounding peak cells and counting query padding.

    Returns
    -------
    logits : Tensor
        Per-query routed scores, with class temperature still unapplied.
    weights : Tensor
        Actual query responsibilities.
    processed : int
        Query slots executed, including padding. Only the support side
        participates as keys, so padding cannot convey another query's data.
    """
    if min(max_batch, cell_budget) <= 0 or train.size(0) != len(labels):
        raise ValueError("Invalid context batching inputs")
    groups, k = plan.ids.shape
    weights = route_mass(plan.layout.weights(query), policy)
    # Sparse loads are computed once. Never include zero-query contexts.
    all_rows = torch.arange(len(query), device=query.device)
    if policy in ("soft", "uniform"):
        jobs = [(i, all_rows) for i in range(groups)]
    else:
        jobs = [(i, torch.where(weights[:, i] > 0)[0]) for i in range(groups)]
        jobs = sorted(((i, rows) for i, rows in jobs if len(rows)), key=lambda v: -len(v[1]))
    if not jobs:
        raise ValueError("No context received any query")
    out = weights.new_zeros(len(query), classes)
    processed = offset = 0
    while offset < len(jobs):
        largest = len(jobs[offset][1])
        limit = max(1, cell_budget // ((k + largest) * train.size(1)))
        chunk = jobs[offset:offset + min(max_batch, limit)]
        offset += len(chunk)
        ids = torch.stack([plan.ids[i] for i, _ in chunk])
        # Only pad the query suffix. Each row is padded with one of its
        # own live queries, with the padding discarded after the forward.
        gather = torch.stack([
            torch.cat((rows, rows[:1].expand(largest - len(rows)))) if len(rows) < largest else rows
            for _, rows in chunk
        ])
        x = torch.cat((train[ids], query[gather]), dim=1)
        if encoder == "standard":
            logits = _batch(model, x, labels[ids], config, classes)
        else:
            logits = tiled_logits(model, x, labels[ids], config, classes, encoder)
        for pred, (i, rows) in zip(logits, chunk):
            out[rows] += pred[:len(rows)] * weights[rows, i, None]
        processed += largest * len(chunk)
    return out, weights, processed
