"""Builds the per-column graph tensors of a micro batch for ``GraphInjector`` from exported GNN representations.

Every dataset comes with a dict written by ``scripts/train_gnn.py export --pair_repr``: ``node_h`` (n, D) and
``pair_z`` (n, n, D) over its observed SCM nodes, and ``col_host`` / ``col_x`` over its columns (the d features in
the order TabICL sees them, then Y). This module expands the node quantities to columns and pads to the batch width.
"""

from __future__ import annotations

from typing import Dict, List

import torch
from torch import Tensor


def build_graph_batch(
    rows: List[Dict[str, Tensor]],
    d: Tensor,
    n_cols: int,
    with_pairs: bool,
    shuffle: bool = False,
    device: str | torch.device = "cpu",
) -> Dict[str, Tensor]:
    """Per-column graph information of a micro batch, padded to ``n_cols`` columns.

    Parameters
    ----------
    rows : list of dict
        Exported graph information of every dataset of the micro batch.

    d : Tensor of shape (B,)
        Number of features of every dataset; must match the exported columns.

    n_cols : int
        Padded number of columns of the micro batch (``X.shape[-1]``).

    with_pairs : bool
        Also build the column-pair tensors (needed for the TF_row bias).

    shuffle : bool, default=False
        Control experiment: randomly permute which column gets which graph information within every table (pair
        rows and columns permuted together), so the information keeps its statistics but no longer matches the data.

    device : str or torch.device, default="cpu"

    Returns
    -------
    dict of Tensor
        ``col_mask`` (B, H) bool, ``col_h`` (B, H, D), ``col_x`` (B, H, col_dim), ``y_rel`` (B, H, D), ``y_same``
        (B, H) bool, ``y_h`` (B, D) (GNN representation of Y's SCM node), ``y_x`` (B, col_dim) (Y's column vector),
        ``col_host`` (B, H) long (SCM node index of every column), and with pairs ``pair_z`` (B, H, H, D), ``pair_same`` (B, H, H) bool. Representations stay fp16.
    """
    B, H = len(rows), n_cols
    D = rows[0]["node_h"].shape[-1]
    col_dim = rows[0]["col_x"].shape[-1]
    out = {
        "col_mask": torch.zeros(B, H, dtype=torch.bool),
        "col_h": torch.zeros(B, H, D, dtype=torch.float16),
        "col_x": torch.zeros(B, H, col_dim),
        "y_rel": torch.zeros(B, H, D, dtype=torch.float16),
        "y_same": torch.zeros(B, H, dtype=torch.bool),
        "y_h": torch.zeros(B, D, dtype=torch.float16),
        "y_x": torch.zeros(B, col_dim),
        "col_host": torch.zeros(B, H, dtype=torch.long),
    }
    if with_pairs:
        out["pair_z"] = torch.zeros(B, H, H, D, dtype=torch.float16)
        out["pair_same"] = torch.zeros(B, H, H, dtype=torch.bool)

    for b, row in enumerate(rows):
        n_feat = int(d[b])
        col_host = row["col_host"].cpu()
        if len(col_host) != n_feat + 1 or n_feat > H:
            raise ValueError(f"dataset {b}: graph has {len(col_host) - 1} features, table has {n_feat} (width {H})")
        host, y_host = col_host[:n_feat], col_host[n_feat]
        col_x = row["col_x"].cpu()[:n_feat]
        if shuffle:
            perm = torch.randperm(n_feat)
            host, col_x = host[perm], col_x[perm]
        node_h = row["node_h"].cpu()
        out["col_mask"][b, :n_feat] = True
        out["col_h"][b, :n_feat] = node_h[host]
        out["col_x"][b, :n_feat] = col_x
        out["y_same"][b, :n_feat] = host == y_host
        out["y_h"][b] = node_h[y_host]
        out["y_x"][b] = row["col_x"].cpu()[n_feat]
        out["col_host"][b, :n_feat] = host
        if "pair_z" in row:
            pair_z = row["pair_z"].cpu()
            out["y_rel"][b, :n_feat] = pair_z[host, y_host]
            if with_pairs:
                out["pair_z"][b, :n_feat, :n_feat] = pair_z[host][:, host]
        elif with_pairs:
            raise KeyError(f"dataset {b}: exported graph has no pair_z; re-export with --pair_repr")
        if with_pairs:
            out["pair_same"][b, :n_feat, :n_feat] = host[:, None] == host[None, :]

    return {k: v.to(device, non_blocking=True) for k, v in out.items()}
