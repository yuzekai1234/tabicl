"""Layer-cut controls for locating when selective reasoning loses information."""

from __future__ import annotations

import torch
from torch import Tensor

from .learning import ICLearning


def prefix_logits(
    predictor: ICLearning,
    support: Tensor,
    query: Tensor,
    ids: Tensor,
    depth: int,
) -> Tensor:
    """Run a full-memory prefix and only update selected rows on its last layer.

    Parameters
    ----------
    support : Tensor of shape (B, N, D)
        Labeled support embeddings.
    query : Tensor of shape (B, Q, D)
        Unlabeled query embeddings.
    ids : Tensor of shape (B, K)
        Positions to carry through the remaining blocks.
    depth : int
        Number of blocks whose keys span all supports. At depth one the full
        memory is projected but only K+Q rows ever receive deep updates. Depth
        greater than one incurs (depth-1) full support attention matrices.
    """
    n, k = support.size(1), ids.size(1)
    blocks = predictor.tf_icl.blocks
    if not 0 <= depth <= len(blocks) or not 1 <= k <= n:
        raise ValueError("Invalid prefix depth or context size")
    h = torch.cat((support, query), dim=1)
    for i in range(depth - 1):
        h = blocks[i](h, train_size=n)
    selected = h.gather(1, ids[..., None].expand(-1, -1, h.size(-1)))
    compressed = torch.cat((selected, h[:, n:]), dim=1)
    if depth:
        bank = h[:, :n]
        compressed = blocks[depth - 1](compressed, k=bank, v=bank)
    for i in range(depth, len(blocks)):
        compressed = blocks[i](compressed, train_size=k)
    out = compressed[:, k:]
    return predictor.decoder(predictor.ln(out) if predictor.norm_first else out).float()
