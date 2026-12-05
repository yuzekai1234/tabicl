"""Injection of SCM graph information into TabICL (docs/delevopment/Inject.md).

Two kinds of information, exported per dataset by ``scripts/train_gnn.py export --pair_repr``:

- **column information** (where a column sits in the causal graph) is added to the summary that the inducing points
  of every ISAB block in TF_col extract from the column;
- **column relations** (how two columns are connected) become a per-head bias of the attention scores between
  feature tokens in TF_row.

Both are computed per column and then pooled per token, because with feature grouping a token mixes several columns
(see ``token_columns``). The output layers are zero-initialized, so a model with injection starts out exactly like the
model without it (e.g. when continuing from a trained baseline).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _mlp(d_in: int, d_out: int, d_hidden: Optional[int] = None) -> nn.Sequential:
    d_hidden = d_hidden or d_out
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


def token_columns(n_cols: int, feature_group: Union[bool, str], group_size: int, device=None) -> Tensor:
    """Columns that make up every feature token of ``ColEmbedding``, shape (G, group_size) or (G, 1).

    Mirrors ``ColEmbedding.feature_grouping``: ``same`` stacks the columns ``(g + 2**i) % n_cols`` into token ``g``
    (so token ``g`` does not contain column ``g`` itself), ``valid`` splits the zero-padded columns into consecutive
    groups. ``n_cols`` is the padded width of the batch, not the feature count of a single table. The index
    ``n_cols`` stands for a padding column without any column behind it.
    """
    if not feature_group:
        return torch.arange(n_cols, device=device)[:, None]
    mode = "same" if feature_group is True else feature_group
    if mode == "same":
        offsets = 2 ** torch.arange(group_size, device=device)
        return (torch.arange(n_cols, device=device)[:, None] + offsets) % n_cols
    n_groups = -(-n_cols // group_size)
    idx = torch.arange(n_groups * group_size, device=device).view(n_groups, group_size)
    return idx.clamp(max=n_cols)


class GraphInjector(nn.Module):
    """Turns per-column graph information into ISAB summary offsets for TF_col and an attention bias for TF_row.

    Parameters
    ----------
    embed_dim : int
        Embedding dimension of TabICL.

    col_num_blocks : int
        Number of ISAB blocks in TF_col; each gets its own summary projection.

    row_nhead : int
        Number of attention heads in TF_row; the bias has one scalar per head.

    feature_group : bool or {"same", "valid"}
        Feature grouping of ``ColEmbedding``.

    feature_group_size : int
        Columns per token when feature grouping is enabled.

    num_cls : int
        Number of CLS tokens prepended in TF_row (and reserved in TF_col); they get no injection.

    inject_col : bool
        Inject column information into TF_col.

    inject_rel : bool
        Inject column relations into TF_row.

    graph_dim : int, default=128
        Size of the exported GNN node and pair representations.

    col_dim : int, default=12
        Size of the column vector of the graph encoding.
    """

    def __init__(
        self,
        embed_dim: int,
        col_num_blocks: int,
        row_nhead: int,
        feature_group: Union[bool, str],
        feature_group_size: int,
        num_cls: int,
        inject_col: bool,
        inject_rel: bool,
        graph_dim: int = 128,
        col_dim: int = 12,
    ):
        super().__init__()
        self.feature_group = feature_group
        self.group_size = feature_group_size if feature_group else 1
        self.num_cls = num_cls
        self.inject_col = inject_col
        self.inject_rel = inject_rel

        if inject_col:
            # z_i = W h_{host(i)} + MLP(col_x_i) + MLP(r_{iY}): node representation, how the column is read from its
            # node, and its relation to the target (Y is not a token, so this cannot go into the TF_row bias)
            self.col_h = nn.Linear(graph_dim, embed_dim)
            self.col_x = _mlp(col_dim, embed_dim)
            self.col_y = _mlp(graph_dim, embed_dim)
            # the pair representation of a node with itself was never trained, so a column on Y's node gets this
            self.same_y = nn.Parameter(torch.randn(graph_dim) * 0.02)
            self.token_mlp = _mlp(self.group_size * embed_dim, embed_dim)
            self.summary_out = nn.ModuleList(nn.Linear(embed_dim, embed_dim) for _ in range(col_num_blocks))
            for layer in self.summary_out:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

        if inject_rel:
            # two columns on the same SCM node (and a column with itself) share the latent variable
            self.same_node = nn.Parameter(torch.randn(graph_dim) * 0.02)
            self.bias_mlp = _mlp(graph_dim, row_nhead, embed_dim)
            nn.init.zeros_(self.bias_mlp[-1].weight)
            nn.init.zeros_(self.bias_mlp[-1].bias)

    def _summaries(self, graph: Dict[str, Tensor], idx: Tensor) -> List[Tensor]:
        mask = graph["col_mask"]
        r_y = torch.where(graph["y_same"][..., None], self.same_y, graph["y_rel"].float())
        z = self.col_h(graph["col_h"].float()) + self.col_x(graph["col_x"].float()) + self.col_y(r_y)
        z = z * mask[..., None]
        # padding column at index H, then gather the columns of every token: (B, G, group_size, E)
        z = F.pad(z, (0, 0, 0, 1))
        tok = self.token_mlp(z[:, idx].flatten(-2))
        tok_mask = F.pad(mask, (0, 1))[:, idx].any(-1)  # tokens without any real column get nothing
        tok = tok * tok_mask[..., None]
        return [F.pad(out(tok), (0, 0, self.num_cls, 0)) for out in self.summary_out]  # (B, C+G, E) each

    def _attn_bias(self, graph: Dict[str, Tensor], idx: Tensor, n_cols: int) -> Tensor:
        mask = graph["col_mask"]
        r = torch.where(graph["pair_same"][..., None], self.same_node, graph["pair_z"].float())
        valid = (mask[:, :, None] & mask[:, None, :]).float()
        # assign[g, c]: how often column c occurs in token g; token pair = mean over its valid column pairs
        assign = torch.zeros(idx.shape[0], n_cols + 1, device=idx.device)
        assign.scatter_add_(1, idx, torch.ones_like(idx, dtype=assign.dtype))
        assign = assign[:, :n_cols].to(r.dtype)
        num = torch.einsum("gh,bhkd,fk->bgfd", assign, r * valid[..., None], assign)
        den = torch.einsum("gh,bhk,fk->bgf", assign, valid.to(r.dtype), assign)
        bias = self.bias_mlp(num / den.clamp(min=1)[..., None]) * (den > 0)[..., None]  # (B, G, G, nhead)
        bias = bias.permute(0, 3, 1, 2)
        return F.pad(bias, (self.num_cls, 0, self.num_cls, 0))  # (B, nhead, C+G, C+G), zero for CLS tokens

    def forward(self, graph: Dict[str, Tensor], n_cols: int) -> Tuple[Optional[List[Tensor]], Optional[Tensor]]:
        """
        Parameters
        ----------
        graph : dict of Tensor
            Per-column graph information of a batch padded to ``n_cols`` columns (see
            ``tabicl.train._graph_batch.build_graph_batch``): ``col_mask`` (B, H), ``col_h`` (B, H, graph_dim),
            ``col_x`` (B, H, col_dim), ``y_rel`` (B, H, graph_dim), ``y_same`` (B, H), and with relations
            ``pair_z`` (B, H, H, graph_dim), ``pair_same`` (B, H, H).

        n_cols : int
            Padded number of columns H of the input table.

        Returns
        -------
        summaries : list of Tensor or None
            One (B, C+G, E) offset per ISAB block of TF_col.

        attn_bias : Tensor or None
            (B, nhead, C+G, C+G) bias of the TF_row attention scores.
        """
        idx = token_columns(n_cols, self.feature_group, self.group_size, device=graph["col_mask"].device)
        summaries = self._summaries(graph, idx) if self.inject_col else None
        attn_bias = self._attn_bias(graph, idx, n_cols) if self.inject_rel else None
        return summaries, attn_bias
