"""Test prefix-only full-table column summaries with the K-row posterior write.

Used in study_selective_global_columns.py on A800. Raw column groups may
touch all N supports, but at the final requested induction the reverse read
is only for K plus Q. The added posterior groups use K summary keys throughout.
"""

from __future__ import annotations

import torch
from torch import Tensor

from tabicl._model._tiled_context import _columns, tiled_rows
from tabicl._model.embedding import ColEmbedding
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL


# ---- Prune before the return path at the cutoff, not after a complete block
def _raw(
    col: ColEmbedding,
    tile: Tensor,
    labels: Tensor,
    keep: Tensor,
    depth: int,
    precision: str,
    omitted: Tensor | None,
) -> Tensor:
    n = labels.size(2)
    k = len(keep) - (tile.size(2) - n)
    src = col.in_linear(tile)
    src[:, :, :n] += labels
    for j, block in enumerate(col.tf_col.blocks):
        global_read = j < depth
        bank = src[:, :, :n if global_read else k]
        if global_read and omitted is not None:
            bank = bank.index_select(2, omitted)
        vectors = block.ind_vectors.expand(src.size(0), src.size(1), -1, -1)
        with torch.autocast(tile.device.type, enabled=precision == "first" and j > 0):
            summary = block.multihead_attn1(vectors, bank, bank)
            if j + 1 == depth:
                src = src.index_select(2, keep)
            src = block.multihead_attn2(src, summary, summary)
    return src


@torch.no_grad()
def carry_rows(
    model: TabICL,
    x: Tensor,
    y: Tensor,
    ids: Tensor,
    config: InferenceConfig,
    depth: int,
    extra: Tensor | None = None,
    omitted_only: bool = False,
    precision: str = "first",
    cells: int = 1 << 19,
) -> Tensor:
    """Compute real K+Q embeddings after the specified number of full column reads."""
    col, row = model.col_embedder, model.row_interactor
    n = len(y)
    if (model.training or x.ndim != 2 or y.ndim != 1 or ids.ndim != 1 or not 0 < len(ids) < n < len(x)
            or not 0 <= depth <= len(col.tf_col.blocks) or precision not in ("first", "fp32")
            or cells <= 0 or not col.target_aware or col.affine):
        raise ValueError("Expected a frozen native support prefix with a valid cut depth")
    keep = torch.cat((ids, torch.arange(n, len(x), device=x.device)))
    if not depth:
        return tiled_rows(model, x[keep][None], y[ids][None], config, precision, cells, extra_groups=extra)
    groups = col.feature_grouping(x[None])
    labels = col.y_encoder(y[None].float()).unsqueeze(1)
    omitted = None
    if omitted_only:
        mask = torch.ones(n, device=x.device, dtype=torch.bool)
        mask[ids] = False
        omitted = mask.nonzero().flatten()
    cls = row.num_cls
    length = len(keep)
    width = groups.size(2) + (0 if extra is None else extra.size(2))
    tile = max(1, cells // len(x))
    output = None
    for i in range(0, groups.size(2), tile):
        values = _raw(col, groups[:, :, i:i + tile].transpose(1, 2), labels, keep, depth, precision, omitted)
        if output is None:
            dtype = values.dtype if config.ROW_CONFIG.use_amp else torch.float32
            output = torch.empty(1, length, cls + width, values.size(-1), device=x.device, dtype=dtype)
        output[:, :, cls + i:cls + i + values.size(1)] = values.transpose(1, 2)
        del values
    if extra is not None:
        if extra.shape[:2] != (1, length) or extra.size(-1) != groups.size(-1):
            raise ValueError("Additional groups must be defined only for K plus Q")
        local = _columns(col, extra.to(groups.dtype).transpose(1, 2), labels.index_select(2, ids), precision)
        output[:, :, cls + groups.size(2):] = local.transpose(1, 2)
    output[:, :, :cls] = row.cls_tokens
    chunk = max(1, cells // (width + cls))
    with torch.autocast(x.device.type, enabled=config.ROW_CONFIG.use_amp):
        return torch.cat([row._aggregate_embeddings(t) for t in output.split(chunk, dim=1)], dim=1)
