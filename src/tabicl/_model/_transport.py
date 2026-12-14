"""Transport deep updates from a small support set to read-only row memory.

Only K active supports and Q queries run residual blocks. Inactive supports can
supply keys/values at designated depths, using the original representation plus
a predicted update. No query contributes to a key, value, anchor or transport map.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .learning import ICLearning


def _gather(bank: Tensor, ids: Tensor) -> Tensor:
    """Gather an independently indexed row set for each batch element."""
    return bank.gather(1, ids.unsqueeze(-1).expand(-1, -1, bank.size(-1)))


def _assignment(keys: Tensor, y: Tensor, ids: Tensor, mode: str) -> Tensor | None:
    """Map each row to active supports. Downstream attention can still distinguish all rows."""
    if mode == "static":
        return None
    if mode == "class":
        matches = y[:, :, None] == y.gather(1, ids)[:, None, :]
        # Mark rows from a missing class with a zero update.
        return F.normalize(matches.float(), p=1, dim=-1)
    with torch.no_grad(), torch.autocast(device_type=keys.device.type, enabled=False):
        norm = F.normalize(keys.float(), dim=-1)
        centers = _gather(norm, ids).transpose(1, 2)
        size = max(1, 2**23 // ids.numel())
        parts = []
        for offset in range(0, norm.size(1), size):
            sim = norm[:, offset:offset + size] @ centers
            if mode == "same":
                sim = sim + 3 * (y[:, offset:offset + size, None] == y.gather(1, ids)[:, None, :])
            elif mode != "near":
                raise ValueError("Unknown transport mode")
            parts.append(sim.argmax(dim=-1))
        return torch.cat(parts, dim=1)


def _refresh(
    support: Tensor,
    ids: Tensor,
    initial: Tensor,
    active: Tensor,
    assignment: Tensor | None,
) -> Tensor:
    """Use exact states for active rows and transported residuals for the rest."""
    bank = support
    if assignment is not None:
        update = active - initial
        if assignment.ndim == 2:
            bank = support + _gather(update, assignment)
        else:
            bank = support + assignment @ update
    return bank.scatter(1, ids.unsqueeze(-1).expand_as(active), active.to(bank.dtype))


def transport_logits(
    predictor: ICLearning,
    support: Tensor,
    query: Tensor,
    keys: Tensor,
    labels: Tensor,
    ids: Tensor,
    mode: str,
    start: int,
) -> Tensor:
    """Retrieve from full memory after a prefix on active rows.

    Parameters
    ----------
    predictor : ICLearning
        Classification head, with label embeddings already applied to support.
    support, keys : Tensor of shape (B, N, D)
        Labeled support and pre-label retrieval vectors respectively.
    query : Tensor of shape (B, Q, D)
        Unlabeled query states.
    labels : Tensor of shape (B, N)
        Ground truth for support only.
    ids : Tensor of shape (B, K)
        Unique support positions for the active set.
    mode : {"static", "class", "near", "same"}
        No update, class mean update, nearest update, or same-class nearest.
    start : int
        Zero-based index of the first block that retrieves from all rows.
    """
    k = ids.size(1)
    assignment = _assignment(keys, labels, ids, mode)
    initial = _gather(support, ids)
    state = torch.cat((initial, query), dim=1)
    for i, block in enumerate(predictor.tf_icl.blocks):
        if i < start:
            state = block(state, train_size=k)
        else:
            memory = _refresh(support, ids, initial, state[:, :k], assignment)
            state = block(state, k=memory, v=memory)
    out = state[:, k:]
    return predictor.decoder(predictor.ln(out) if predictor.norm_first else out).float()
