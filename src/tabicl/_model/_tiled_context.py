"""Bounded column and row tiles for fixed-size, same-vocabulary contexts.

The official execution manager fits arbitrary device and host budgets. On a
known device, a fixed cell limit avoids probing memory before every small
context. No new parameters are used. This module also implements the same
execution path for a complete, unpartitioned support set as a speed control.
"""

from __future__ import annotations

import torch
from torch import Tensor

from ._selective import read_context
from .embedding import ColEmbedding
from .inference_config import InferenceConfig
from .tabicl import TabICL


# ---- Keep target-aware columns independent across contexts
PRECISIONS = ("inherit", "fp32", "amp", "stem", "summary", "first")


def _columns(
    col: ColEmbedding,
    features: Tensor,
    target: Tensor,
    precision: str,
) -> Tensor:
    """Evaluate a tile of feature groups. No query can update an inducing point."""
    k = target.size(2)
    device = features.device.type
    with torch.autocast(device, enabled=precision == "amp"):
        src = col.in_linear(features)
        src[:, :, :k] = src[:, :, :k] + target
    for j, block in enumerate(col.tf_col.blocks):
        # Use the ordinary induced attention projections. Input tokens are
        # genuine columns here, never the reserved dummy CLS positions.
        vectors = block.ind_vectors.expand(src.size(0), src.size(1), -1, -1)
        bank = src[:, :, :k]
        full = precision == "fp32" or (precision == "first" and j == 0)
        with torch.autocast(device, enabled=not full and precision != "summary"):
            summary = block.multihead_attn1(vectors, bank, bank)
        with torch.autocast(device, enabled=not full):
            src = block.multihead_attn2(src, summary, summary)
    return src


@torch.no_grad()
def tiled_rows(
    model: TabICL,
    x: Tensor,
    y: Tensor,
    config: InferenceConfig,
    precision: str = "inherit",
    cell_limit: int = 1 << 19,
    extra_groups: Tensor | None = None,
) -> Tensor:
    """Encode equal-sized contexts on the current device without automatic offload.

    Parameters
    ----------
    model : TabICL
        Frozen native-class model with target-aware non-affine column embeddings.
    x : Tensor of shape (batch, support + queries, features)
        Preprocessed features for independent contexts.
    y : Tensor of shape (batch, support)
        Only the visible labels.
    config : InferenceConfig
        Sets inherited precision and row mixed precision.
    precision : {"inherit", "fp32", "amp", "stem", "summary", "first"}
        The last three modes keep the column input and label projections
        in FP32. "summary" additionally protects the support-to-inducing
        attention. "first" protects the entire first column block.
    cell_limit : int
        Maximum cells per temporary attention tile when a complete column
        and a complete row each fit. The result and the input still have
        to fit on the device. There is no automatic disk or CPU offload.
    extra_groups : Tensor, optional
        Extra groups of shape (batch, rows, groups, group_width), appended
        after raw feature grouping. Raw group membership remains unchanged.
    """
    col, row = model.col_embedder, model.row_interactor
    if (model.training or not col.target_aware or col.affine or not model.max_classes or precision not in PRECISIONS
            or x.ndim != 3 or y.ndim != 2 or x.size(0) != y.size(0) or not 0 < y.size(1) <= x.size(1)
            or min(cell_limit, x.size(0), x.size(2)) <= 0):
        raise ValueError("Expected native target-aware contexts without affine column scaling")
    if precision == "inherit":
        precision = "amp" if config.COL_CONFIG.use_amp else "fp32"
    groups = col.feature_grouping(x)
    if extra_groups is not None:
        if (extra_groups.ndim != 4 or extra_groups.shape[:2] != groups.shape[:2]
                or extra_groups.size(3) != groups.size(3) or extra_groups.device != x.device):
            raise ValueError("Additional feature groups must match the original rows and group width")
        groups = torch.cat((groups, extra_groups.to(groups.dtype)), dim=2)
    batch, length, width = groups.shape[:3]
    cls = row.num_cls
    tile = max(1, cell_limit // (batch * length))
    with torch.autocast(x.device.type, enabled=precision == "amp"):
        target = col.y_encoder(y.float()).unsqueeze(1)
    # The row block overwrites the reserved CLS slots. Computing column
    # embeddings for those dummy columns would have no effect on a real row.
    output = None
    for start in range(0, width, tile):
        stop = min(start + tile, width)
        values = _columns(col, groups[:, :, start:stop].transpose(1, 2), target, precision)
        if output is None:
            dtype = values.dtype if config.ROW_CONFIG.use_amp else torch.float32
            output = torch.empty(batch, length, width + cls, values.size(-1), device=x.device, dtype=dtype)
        output[:, :, cls + start:cls + stop] = values.transpose(1, 2)
        del values
    del target, groups
    output[:, :, :cls] = row.cls_tokens
    window = max(1, cell_limit // (batch * (width + cls)))
    with torch.autocast(x.device.type, enabled=config.ROW_CONFIG.use_amp):
        reps = [row._aggregate_embeddings(rows) for rows in output.split(window, dim=1)]
    return torch.cat(reps, dim=1)


@torch.no_grad()
def tiled_logits(
    model: TabICL,
    x: Tensor,
    y: Tensor,
    config: InferenceConfig,
    classes: int,
    precision: str = "inherit",
    cell_limit: int = 1 << 19,
    extra_groups: Tensor | None = None,
) -> Tensor:
    """Use the standard ICL head after fixed-size encoder tiles."""
    if not 2 <= classes <= model.max_classes or x.size(1) <= y.size(1):
        raise ValueError("Expected at least one query and a native class count")
    rows = tiled_rows(model, x, y, config, precision, cell_limit, extra_groups)
    k = y.size(1)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        support = model.icl_predictor.prepare_repr_cache(rows[:, :k].clone(), y)
        return read_context(model.icl_predictor, support, rows[:, k:], classes)
