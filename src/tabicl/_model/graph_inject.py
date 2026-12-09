"""Injection of SCM graph information into TabICL (docs/delevopment/Inject.md).

Two kinds of information, exported per dataset by ``scripts/train_gnn.py export --pair_repr``:

- **column information** (where a column sits in the causal graph): in v1 it is added to the ISAB summaries of
  TF_col; in v2 (``col_v2=True``) it modulates the inducing points on the query side via FiLM (avoiding stage-2
  softmax cancellation), adds a direct column-role residual at the exit of ``ColEmbedding``, enriches ``same_y`` with
  Y's own GNN node representation, and tags each SCM node with a random Haar-orthogonal node ID;
- **column relations** (how two columns are connected): in v1 they are mean-pooled per token pair into a shared
  TF_row attention bias on ``blocks[:-1]``; in v2 (``rel_v2=True``) column-pair features are pooled with both ``max``
  and ``mean`` into per-block head biases, and ``CLS <-> token`` biases are added across all TF_row blocks including
  the final CLS readout block.

All output projections are zero-initialized, so an injected model starts out bit-identically to the baseline.

``ColInjector`` is the lean variant for the column-level representations of the self-supervised column encoder
(``tabicl._colssl``): one column vector and one column-pair representation, fed into the same v2 entry points.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _mlp(d_in: int, d_out: int, d_hidden: Optional[int] = None) -> nn.Sequential:
    d_hidden = d_hidden or d_out
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


def _zero_linear(d_in: int, d_out: int) -> nn.Linear:
    layer = nn.Linear(d_in, d_out)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _random_node_ids(col_host: Tensor, dim: int) -> Tensor:
    """Per-table random Haar-orthogonal vectors indexed by SCM host node, shape (B, H, dim).

    Distinguishes structurally symmetric SCM nodes (e.g. two isomorphic root parents of Y) while giving identical
    vectors to columns hosted by the same node, without leaking the topological index of ``col_host``.
    """
    B = col_host.shape[0]
    n_nodes = max(dim, int(col_host.max().item()) + 1)
    with torch.autocast(device_type=col_host.device.type, enabled=False):
        g = torch.randn(B, n_nodes, n_nodes, device=col_host.device, dtype=torch.float32)
        q, r = torch.linalg.qr(g)
        d_sign = torch.diagonal(r, dim1=-2, dim2=-1).sign()
        d_sign = torch.where(d_sign == 0, torch.ones_like(d_sign), d_sign)
        q = q * d_sign.unsqueeze(-2)
    return q[:, :, :dim].gather(1, col_host.unsqueeze(-1).expand(-1, -1, dim))


def order_columns_by_node(X: Tensor, graph: Dict[str, Tensor]) -> Tuple[Tensor, Dict[str, Tensor]]:
    """Permutes valid columns so columns sharing an SCM node become contiguous, keeping cluster order uniform.

    Grouping same-node columns together lets ``ColEmbedding.feature_grouping`` pack sibling observations of the same
    latent node into the same 3-column token while keeping marginal column positions uniform for TF_row's RoPE. Padded
    columns (``col_mask == False``) stay fixed at the end.
    """
    mask, col_host = graph["col_mask"], graph["col_host"]
    B, H = mask.shape
    n_nodes = max(32, int(col_host.max().item()) + 1)
    cluster_rank = torch.rand(B, n_nodes, device=X.device).argsort(dim=-1)
    col_key = cluster_rank.gather(1, col_host)
    col_key = torch.where(mask, col_key, n_nodes + torch.arange(H, device=X.device)[None, :])
    perm = col_key.argsort(dim=-1, stable=True)  # (B, H)

    X_out = X.gather(-1, perm[:, None, :].expand_as(X))
    g_out: Dict[str, Tensor] = {}
    for k, v in graph.items():
        if k in ("col_mask", "col_host", "y_same"):
            g_out[k] = v.gather(1, perm)
        elif k in ("col_h", "col_x", "y_rel"):
            g_out[k] = v.gather(1, perm[..., None].expand_as(v))
        elif k == "pair_same":
            t = v.gather(1, perm[:, :, None].expand_as(v))
            g_out[k] = t.gather(2, perm[:, None, :].expand_as(v))
        elif k == "pair_z":
            t = v.gather(1, perm[:, :, None, None].expand_as(v))
            g_out[k] = t.gather(2, perm[:, None, :, None].expand_as(v))
        else:
            g_out[k] = v
    return X_out, g_out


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


def _rel_v2_biases(
    mod: nn.Module, r: Tensor, valid: Tensor, tok: Tensor, tok_mask: Tensor, idx: Tensor, n_cols: int
) -> List[Tensor]:
    """v2 TF_row attention biases: token-pair biases from column pairs plus ``CLS <-> token`` biases.

    Shared by ``GraphInjector`` (rel_v2) and ``ColInjector``; ``mod`` provides ``pair_in``, ``pair_out``,
    ``cls_in``, ``cls_q_out``, ``cls_k_out``, ``cls_last_out``, ``num_cls``, ``row_nhead`` and ``row_num_blocks``.

    Parameters
    ----------
    r : Tensor of shape (B, H, H, D)
        Column-pair features.

    valid : Tensor of shape (B, H, H)
        Pairs of two valid columns.

    tok, tok_mask : Tensor of shape (B, G, E) and (B, G)
        Per-token column representation and validity (``CLS <-> token`` biases).

    idx : Tensor of shape (G, group_size)
        Columns of every token (``token_columns``).

    n_cols : int

    Returns
    -------
    list of Tensor
        (B, nhead, C+G, C+G) for every block but the last, then (B, nhead, C, C+G) for the CLS readout block.
    """
    B, G, _ = tok.shape
    C, H_head = mod.num_cls, mod.row_nhead
    n_pair_blocks = max(mod.row_num_blocks - 1, 0)

    cls_feat = mod.cls_in(tok) * tok_mask[..., None]  # (B, G, E)
    tm = tok_mask.to(cls_feat.dtype)
    biases: List[Tensor] = []

    if n_pair_blocks > 0:
        p_col = mod.pair_in(r)  # (B, H, H, d_pair), GELU >= -0.17 everywhere

        # Mean over valid column pairs in (idx[g], idx[f])
        assign = torch.zeros(G, n_cols + 1, device=idx.device, dtype=p_col.dtype)
        assign.scatter_add_(1, idx, torch.ones_like(idx, dtype=p_col.dtype))
        assign = assign[:, :n_cols]
        vf = valid.to(p_col.dtype)
        num = torch.einsum("gh,bhkd,fk->bgfd", assign, p_col * vf[..., None], assign)
        den = torch.einsum("gh,bhk,fk->bgf", assign, vf, assign)
        has_pair = den > 0  # (B, G, G)
        p_mean = num / den.clamp(min=1)[..., None]

        # Associative max over valid column pairs in (idx[g], idx[f]); -1e4 is safely below min(GELU) = -0.17
        if idx.shape[1] == 1 and G == n_cols:
            p_max = p_col * vf[..., None]
        else:
            p_pad = F.pad(p_col.masked_fill(~valid[..., None], -1e4), (0, 0, 0, 1, 0, 1), value=-1e4)
            p_max = p_pad[:, :, idx].amax(dim=3)[:, idx].amax(dim=2)
            p_max = torch.where(has_pair[..., None], p_max, torch.zeros_like(p_max))

        pair_feat = torch.cat([p_mean, p_max], dim=-1)
        pair_bias = mod.pair_out(pair_feat) * has_pair.to(pair_feat.dtype)[..., None]
        pair_bias = pair_bias.view(B, G, G, n_pair_blocks, H_head).permute(0, 3, 4, 1, 2)

        cls_q = (mod.cls_q_out(cls_feat) * tm[..., None]).view(B, G, n_pair_blocks, C, H_head)
        cls_q = cls_q.permute(0, 2, 4, 3, 1)  # (B, L_pair, nhead, C, G)
        cls_k = (mod.cls_k_out(cls_feat) * tm[..., None]).view(B, G, n_pair_blocks, C, H_head)
        cls_k = cls_k.permute(0, 2, 4, 1, 3)  # (B, L_pair, nhead, G, C)

        cls_cls = pair_bias.new_zeros(B, H_head, C, C)
        for l in range(n_pair_blocks):
            top = torch.cat([cls_cls, cls_q[:, l]], dim=-1)  # (B, nhead, C, C+G)
            bot = torch.cat([cls_k[:, l], pair_bias[:, l]], dim=-1)  # (B, nhead, G, C+G)
            biases.append(torch.cat([top, bot], dim=-2))  # (B, nhead, C+G, C+G)

    last_cls_q = (mod.cls_last_out(cls_feat) * tm[..., None]).view(B, G, C, H_head).permute(0, 3, 2, 1)
    biases.append(F.pad(last_cls_q, (C, 0)))  # (B, nhead, C, C+G)
    return biases


class GraphInjector(nn.Module):
    """Turns per-column graph information into TF_col modulations and TF_row attention biases.

    Parameters
    ----------
    embed_dim : int
        Embedding dimension of TabICL.

    col_num_blocks : int
        Number of ISAB blocks in TF_col.

    row_nhead : int
        Number of attention heads in TF_row.

    feature_group : bool or {"same", "valid"}
        Feature grouping of ``ColEmbedding``.

    feature_group_size : int
        Columns per token when feature grouping is enabled.

    num_cls : int
        Number of CLS tokens prepended in TF_row (and reserved in TF_col).

    inject_col : bool
        Inject column information into TF_col.

    inject_rel : bool
        Inject column relations into TF_row.

    graph_dim : int, default=128
        Size of the exported GNN node and pair representations.

    col_dim : int, default=12
        Size of the column vector of the graph encoding.

    row_num_blocks : int, default=3
        Number of attention blocks in TF_row (used when ``rel_v2=True`` for per-block biases).

    col_v2 : bool, default=False
        Use query-side inducing-point FiLM, direct ``ColEmbedding`` exit residual, ``y_h``-contextualized ``same_y``,
        and random Haar-orthogonal SCM node IDs instead of v1 summary offsets.

    rel_v2 : bool, default=False
        Use ``max + mean`` column-pair pooling, per-block head weights, and ``CLS <-> token`` biases across all TF_row
        blocks (including the final CLS readout block) instead of v1 mean-pooled shared biases.

    node_id_dim : int, default=32
        Dimension of random Haar-orthogonal SCM node IDs when ``col_v2`` or ``rel_v2`` is enabled.

    y_col_x : bool, default=False
        Also add an embedding of Y's own column vector (``graph["y_x"]``, e.g. its converter mode, i.e. how noisy the
        label is) to every column. Y is not a column of TabICL, so without it Y's column vector is never used.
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
        row_num_blocks: int = 3,
        col_v2: bool = False,
        rel_v2: bool = False,
        node_id_dim: int = 32,
        y_col_x: bool = False,
    ):
        super().__init__()
        self.y_col_x = y_col_x
        self.embed_dim = embed_dim
        self.row_num_blocks = row_num_blocks
        self.row_nhead = row_nhead
        self.feature_group = feature_group
        self.group_size = feature_group_size if feature_group else 1
        self.num_cls = num_cls
        self.inject_col = inject_col
        self.inject_rel = inject_rel
        self.col_v2 = col_v2
        self.rel_v2 = rel_v2
        self.node_id_dim = node_id_dim

        # Token-level column + target-relation encoder (shared by inject_col and rel_v2's CLS <-> token biases)
        self._has_tok_enc = inject_col or (inject_rel and rel_v2)
        self._enrich_col = (inject_col and col_v2) or (inject_rel and rel_v2)
        if self._has_tok_enc:
            self.col_h = nn.Linear(graph_dim, embed_dim)
            self.col_x = _mlp(col_dim, embed_dim)
            self.col_y = _mlp(graph_dim, embed_dim)
            self.same_y = nn.Parameter(torch.randn(graph_dim) * 0.02)
            if self._enrich_col:
                self.same_y_node = nn.Linear(graph_dim, graph_dim)
                self.col_node_id = nn.Linear(node_id_dim, embed_dim, bias=False)
            if y_col_x:
                self.col_yx = _mlp(col_dim, embed_dim)
            self.token_mlp = _mlp(self.group_size * embed_dim, embed_dim)

        if inject_col:
            if col_v2:
                self.ind_film_out = nn.ModuleList(_zero_linear(embed_dim, 2 * embed_dim) for _ in range(col_num_blocks))
                self.col_out = _zero_linear(embed_dim, embed_dim)
            else:
                self.summary_out = nn.ModuleList(_zero_linear(embed_dim, embed_dim) for _ in range(col_num_blocks))

        if inject_rel:
            self.same_node = nn.Parameter(torch.randn(graph_dim) * 0.02)
            if rel_v2:
                n_pair_blocks = max(row_num_blocks - 1, 0)
                d_pair = embed_dim // 2
                if n_pair_blocks > 0:
                    self.pair_in = nn.Sequential(nn.Linear(graph_dim, d_pair), nn.GELU())
                    self.pair_out = _zero_linear(2 * d_pair, n_pair_blocks * row_nhead)
                    self.cls_q_out = _zero_linear(embed_dim, n_pair_blocks * num_cls * row_nhead)
                    self.cls_k_out = _zero_linear(embed_dim, n_pair_blocks * num_cls * row_nhead)
                self.cls_in = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU())
                self.cls_last_out = _zero_linear(embed_dim, num_cls * row_nhead)
            else:
                self.bias_mlp = _mlp(graph_dim, row_nhead, embed_dim)
                nn.init.zeros_(self.bias_mlp[-1].weight)
                nn.init.zeros_(self.bias_mlp[-1].bias)

    def _token_repr(self, graph: Dict[str, Tensor], idx: Tensor) -> Tuple[Tensor, Tensor]:
        """Per-token column representation ``tok`` (B, G, E) and validity mask ``tok_mask`` (B, G)."""
        mask = graph["col_mask"]
        if self._enrich_col:
            same_y = (self.same_y + self.same_y_node(graph["y_h"].float()))[:, None, :]
        else:
            same_y = self.same_y
        r_y = torch.where(graph["y_same"][..., None], same_y, graph["y_rel"].float())
        z = self.col_h(graph["col_h"].float()) + self.col_x(graph["col_x"].float()) + self.col_y(r_y)
        if self._enrich_col:
            node_id = _random_node_ids(graph["col_host"], self.node_id_dim)
            z = z + self.col_node_id(node_id)
        if self.y_col_x:
            z = z + self.col_yx(graph["y_x"].float())[:, None, :]
        z = z * mask[..., None]
        z = F.pad(z, (0, 0, 0, 1))
        tok = self.token_mlp(z[:, idx].flatten(-2))
        tok_mask = F.pad(mask, (0, 1))[:, idx].any(-1)
        tok = tok * tok_mask[..., None]
        return tok, tok_mask

    def _attn_bias_v1(self, graph: Dict[str, Tensor], idx: Tensor, n_cols: int) -> Tensor:
        mask = graph["col_mask"]
        r = torch.where(graph["pair_same"][..., None], self.same_node, graph["pair_z"].float())
        valid = (mask[:, :, None] & mask[:, None, :]).float()
        assign = torch.zeros(idx.shape[0], n_cols + 1, device=idx.device)
        assign.scatter_add_(1, idx, torch.ones_like(idx, dtype=assign.dtype))
        assign = assign[:, :n_cols].to(r.dtype)
        num = torch.einsum("gh,bhkd,fk->bgfd", assign, r * valid[..., None], assign)
        den = torch.einsum("gh,bhk,fk->bgf", assign, valid.to(r.dtype), assign)
        bias = self.bias_mlp(num / den.clamp(min=1)[..., None]) * (den > 0)[..., None]  # (B, G, G, nhead)
        bias = bias.permute(0, 3, 1, 2)
        return F.pad(bias, (self.num_cls, 0, self.num_cls, 0))  # (B, nhead, C+G, C+G), zero for CLS tokens

    def _attn_bias_v2(
        self, graph: Dict[str, Tensor], tok: Tensor, tok_mask: Tensor, idx: Tensor, n_cols: int
    ) -> List[Tensor]:
        mask = graph["col_mask"]
        valid = mask[:, :, None] & mask[:, None, :]  # (B, H, H)
        r = torch.where(graph["pair_same"][..., None], self.same_node, graph["pair_z"].float())
        return _rel_v2_biases(self, r, valid, tok, tok_mask, idx, n_cols)

    def forward(
        self, graph: Dict[str, Tensor], n_cols: int
    ) -> Tuple[Optional[List[Tensor]], Optional[List[Tensor]], Optional[Tensor], Optional[Union[Tensor, List[Tensor]]]]:
        """
        Parameters
        ----------
        graph : dict of Tensor
            Per-column graph information of a batch padded to ``n_cols`` columns (see
            ``tabicl.train._graph_batch.build_graph_batch``).

        n_cols : int
            Padded number of columns H of the input table.

        Returns
        -------
        summaries : list of Tensor or None
            v1 summary offsets of shape (B, C+G, E) per TF_col block.

        ind_films : list of Tensor or None
            v2 query-side FiLM parameters of shape (B, C+G, 2*E) per TF_col block.

        col_residual : Tensor or None
            v2 direct column-role residual of shape (B, C+G, E) added at ``ColEmbedding`` exit.

        attn_bias : Tensor or list of Tensor or None
            v1 single (B, nhead, C+G, C+G) tensor or v2 per-block list of TF_row attention biases.
        """
        idx = token_columns(n_cols, self.feature_group, self.group_size, device=graph["col_mask"].device)
        tok, tok_mask = self._token_repr(graph, idx) if self._has_tok_enc else (None, None)

        summaries, ind_films, col_residual = None, None, None
        if self.inject_col:
            assert tok is not None and tok_mask is not None
            tm = tok_mask[..., None].to(tok.dtype)
            if self.col_v2:
                ind_films = [F.pad(out(tok) * tm, (0, 0, self.num_cls, 0)) for out in self.ind_film_out]
                col_residual = F.pad(self.col_out(tok) * tm, (0, 0, self.num_cls, 0))
            else:
                summaries = [F.pad(out(tok) * tm, (0, 0, self.num_cls, 0)) for out in self.summary_out]

        attn_bias: Optional[Union[Tensor, List[Tensor]]] = None
        if self.inject_rel:
            if self.rel_v2:
                assert tok is not None and tok_mask is not None
                attn_bias = self._attn_bias_v2(graph, tok, tok_mask, idx, n_cols)
            else:
                attn_bias = self._attn_bias_v1(graph, idx, n_cols)

        return summaries, ind_films, col_residual, attn_bias


class ColInjector(nn.Module):
    """Lean injector for column-level representations of the self-supervised column encoder (``tabicl._colssl``).

    ``GraphInjector`` was built around SCM-node representations: columns of one node shared ``node_h``, so a column
    vector ``col_x``, "same node" vectors for undefined node pairs, Y's own node vectors and random node IDs had to be
    added on top. The column encoder gives every column its own representation and every column pair (Y included)
    its own pair representation, so all of these become redundant. Two inputs remain:

    - the column vector ``c_i = W [h_i ; r_iY]``: Y is not a TF_row token of TabICL, so the relation to Y can only
      enter through the column, and ``r_iY`` is what the frozen pair readout already decodes from ``h_i`` and ``h_Y``;
    - the column-pair representation ``r_ij``.

    They use the v2 entry points of ``GraphInjector`` unchanged: ``c`` drives the query-side inducing-point FiLM of
    TF_col, the ``ColEmbedding`` exit residual and the ``CLS <-> token`` biases; ``r`` drives the token-pair biases of
    TF_row (max + mean pooled over the columns of each token pair). All output projections are zero-initialized.

    Parameters
    ----------
    embed_dim : int

    col_num_blocks : int

    row_nhead : int

    feature_group : bool or {"same", "valid"}

    feature_group_size : int

    num_cls : int

    row_num_blocks : int

    col_dim : int
        Size of the column representation ``h`` (``set_dim`` of the encoder).

    pair_dim : int
        Size of the pair representation ``r`` (``pair_dim`` of the encoder).
    """

    def __init__(
        self,
        embed_dim: int,
        col_num_blocks: int,
        row_nhead: int,
        feature_group: Union[bool, str],
        feature_group_size: int,
        num_cls: int,
        row_num_blocks: int,
        col_dim: int,
        pair_dim: int,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.row_num_blocks = row_num_blocks
        self.row_nhead = row_nhead
        self.feature_group = feature_group
        self.group_size = feature_group_size if feature_group else 1
        self.num_cls = num_cls

        # column vector -> per-token representation (tokens hold group_size columns)
        self.col_in = nn.Linear(col_dim + pair_dim, embed_dim)
        self.token_mlp = _mlp(self.group_size * embed_dim, embed_dim)

        # TF_col: query-side FiLM per ISAB block and the exit residual
        self.ind_film_out = nn.ModuleList(_zero_linear(embed_dim, 2 * embed_dim) for _ in range(col_num_blocks))
        self.col_out = _zero_linear(embed_dim, embed_dim)

        # TF_row: token-pair biases for every block but the last, CLS <-> token biases for all blocks
        n_pair_blocks = max(row_num_blocks - 1, 0)
        d_pair = embed_dim // 2
        if n_pair_blocks > 0:
            self.pair_in = nn.Sequential(nn.Linear(pair_dim, d_pair), nn.GELU())
            self.pair_out = _zero_linear(2 * d_pair, n_pair_blocks * row_nhead)
            self.cls_q_out = _zero_linear(embed_dim, n_pair_blocks * num_cls * row_nhead)
            self.cls_k_out = _zero_linear(embed_dim, n_pair_blocks * num_cls * row_nhead)
        self.cls_in = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.GELU())
        self.cls_last_out = _zero_linear(embed_dim, num_cls * row_nhead)

    def forward(
        self, cols: Dict[str, Tensor], n_cols: int
    ) -> Tuple[None, List[Tensor], Tensor, List[Tensor]]:
        """
        Parameters
        ----------
        cols : dict of Tensor
            ``col_mask`` (B, H) bool, ``col_h`` (B, H, col_dim), ``y_rel`` (B, H, pair_dim) and ``pair_z``
            (B, H, H, pair_dim), see ``TabICL._colssl_inputs``.

        n_cols : int
            Padded number of columns H of the input table.

        Returns
        -------
        Same layout as ``GraphInjector.forward``: ``summaries`` is always None.
        """
        mask = cols["col_mask"]
        idx = token_columns(n_cols, self.feature_group, self.group_size, device=mask.device)

        z = self.col_in(torch.cat([cols["col_h"], cols["y_rel"]], dim=-1)) * mask[..., None]
        z = F.pad(z, (0, 0, 0, 1))  # index n_cols = padding column of a token
        tok = self.token_mlp(z[:, idx].flatten(-2))
        tok_mask = F.pad(mask, (0, 1))[:, idx].any(-1)
        tok = tok * tok_mask[..., None]
        tm = tok_mask[..., None].to(tok.dtype)

        ind_films = [F.pad(out(tok) * tm, (0, 0, self.num_cls, 0)) for out in self.ind_film_out]
        col_residual = F.pad(self.col_out(tok) * tm, (0, 0, self.num_cls, 0))

        valid = mask[:, :, None] & mask[:, None, :]
        attn_bias = _rel_v2_biases(self, cols["pair_z"], valid, tok, tok_mask, idx, n_cols)
        return None, ind_films, col_residual, attn_bias
