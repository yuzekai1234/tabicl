"""Fold the support-specific column encoder into a much cheaper row memory.

This is a per-table approximation to the row Transformer. Its inputs are the
same target-aware cell embeddings used by TabICLv2. Only the K active rows and
queries use the complete row Transformer, and each of those representations is
exact. A regression on the K pairs gives one memory vector for every other
support row. Queries never participate in fitting this approximation.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from ._selective import RowMemory
from .inference_config import InferenceConfig
from .tabicl import TabICL


# ---- Column sketches
def _sketch(
    model: TabICL,
    cells: Tensor,
    mode: str,
    device: torch.device,
    amp: bool,
    width: int = 512,
) -> Tensor:
    """Compress all support cells, preserving label and column alignment."""
    if mode not in ("columns", "cls"):
        raise ValueError("Unknown row sketch")
    row = model.row_interactor
    c = row.num_cls
    d = (cells.size(1) - c) * cells.size(2)
    projection = None
    if mode == "columns" and d > width:
        # Deterministic projection. The same matrix is used on every support
        # regardless of its class or of which rows will be promoted.
        gen = torch.Generator(device=device).manual_seed(7531)
        projection = torch.randn(d, width, device=device, generator=gen) / d**0.5
    chunk = max(1, min(8192, (1 << 23) // max(1, d)))
    result = []
    for block in cells.split(chunk):
        tokens = block[:, c:].to(device)
        if mode == "columns":
            with torch.autocast(device.type, enabled=False):
                feats = tokens.float().flatten(1)
                result.append(feats if projection is None else feats @ projection)
        else:
            with torch.autocast(device.type, enabled=amp):
                # Evaluate the *first* block at the CLS queries only. There
                # are no feature-to-feature or subsequent row updates here.
                cls = row.cls_tokens.to(tokens.dtype).expand(len(block), -1, -1)
                all_tokens = torch.cat((cls, tokens), dim=1)
                hidden = row.tf_row.blocks[0](cls, k=all_tokens, v=all_tokens, rope=row.tf_row.rope)
                result.append(hidden.flatten(1).float())
    return torch.cat(result)


def _reconstruct(design: Tensor, y: Tensor, ids: Tensor, rows: Tensor, classes: int) -> Tensor:
    """Ridge map from a column sketch to full row states, leaving active states intact."""
    if len(ids) == len(y):
        return torch.empty_like(rows).index_copy_(0, ids, rows)
    with torch.autocast(design.device.type, enabled=False):
        scale, mean = torch.std_mean(design[ids].float(), dim=0, correction=0)
        z = ((design.float() - mean) / scale.clamp_min(1e-4)).clamp(-6, 6)
        hot = F.one_hot(y.long(), classes).float()
        z = torch.cat((z, 3 * (hot - hot[ids].mean(0))), dim=-1)
        za = z[ids]
        target = rows.float()
        bias = target.mean(0)
        reg = max(1.0, 0.008 * len(ids))
        if len(ids) >= z.size(1):
            gram = za.T @ za
            gram.diagonal().add_(reg)
            coef = torch.linalg.solve(gram, za.T @ (target - bias))
        else:
            gram = za @ za.T
            gram.diagonal().add_(reg)
            coef = za.T @ torch.linalg.solve(gram, target - bias)
        all_rows = (z @ coef + bias).to(rows.dtype)
        all_rows[ids] = rows
        return all_rows


# ---- Restricted front end
@torch.no_grad()
def column_memory(
    model: TabICL,
    x: Tensor,
    y: Tensor,
    ids: Tensor,
    config: InferenceConfig,
    classes: int,
    mode: str,
) -> RowMemory:
    """Encode one view with an all-support column pass and a restricted row pass.

    The column module is unchanged. Inactive rows have either a linear sketch of
    all their contextual cells or a CLS-only read from the first row block.
    """
    n, k = len(y), len(ids)
    if (model.training or x.ndim != 2 or not 0 < k <= n < len(x) or ids.ndim != 1
            or ids.min() < 0 or ids.max() >= n or ids.unique().numel() != k):
        raise ValueError("Expected distinct support rows, queries and an eval-mode model")
    cells = model.col_embedder(
        x[None], y_train=y[None], embed_with_test=False, mgr_config=config.COL_CONFIG,
    )[0]
    pos = torch.cat((ids, torch.arange(n, len(x), device=x.device)))
    compact = cells.index_select(0, pos.to(cells.device))
    rows = model.row_interactor(compact[None], mgr_config=config.ROW_CONFIG)[0].to(x.device)
    del compact
    summary = _sketch(model, cells[:n], mode, x.device, config.ROW_CONFIG.use_amp)
    del cells
    keys = _reconstruct(summary, y, ids, rows[:k], classes)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        support = model.icl_predictor.prepare_repr_cache(keys.clone()[None], y[None])[0]
    return RowMemory(keys, support, rows[k:], y.long(), classes, raw=x)
