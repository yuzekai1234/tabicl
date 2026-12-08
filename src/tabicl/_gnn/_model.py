"""Direction-aware GINE (Dir-GINE) on dense SCM-level graphs (docs/delevopment/GNN.md, section 1).

Graphs are dense and padded (see ``_data.collate_graphs``): node tensors are ``(B, H, d)`` and edge tensors
``(B, 3, H, H, ...)`` indexed ``[b, r, target, source]``. With at most 32 nodes per graph this is cheaper and much
simpler than sparse message passing, and needs no PyG.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from tabicl.prior.graph_lib._encoding import EDGE_DIM, ET_CHILD, ET_CONF, ET_PARENT, NODE_DIM


def _mlp(d_in: int, d_out: int, d_hidden: int | None = None) -> nn.Sequential:
    d_hidden = d_hidden or d_out
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


def expand_edge_direction(edge_attr: torch.Tensor) -> torch.Tensor:
    """Direction-aware 32-dim edge input (Encoding.md, section 3 step 3).

    ``->``: ``[x; 0]``, ``<-``: ``[0; x]``, ``<->``: ``[x; x]``, so the edge MLP sees the direction inside its input
    instead of as an additive offset.

    Parameters
    ----------
    edge_attr : Tensor of shape (B, 3, H, H, 16)
        Projected edge vectors in ``[b, r, target, source]`` layout.

    Returns
    -------
    Tensor of shape (B, 3, H, H, 32)
    """
    n_rel = edge_attr.shape[1]
    first = torch.ones(n_rel, device=edge_attr.device, dtype=edge_attr.dtype)
    second = torch.ones_like(first)
    first[ET_CHILD] = 0.0
    second[ET_PARENT] = 0.0
    shape = (1, n_rel, 1, 1, 1)
    return torch.cat([edge_attr * first.view(shape), edge_attr * second.view(shape)], dim=-1)


class DirGINELayer(nn.Module):
    """One Dir-GINE layer.

    ``m_a = sum_r W_r sum_{s in N_r(a)} ReLU(h_s + e_sa)`` followed by
    ``h_a <- LayerNorm(h_a + MLP((1 + eps) h_a + m_a))``.

    Parameters
    ----------
    d : int
        Hidden size.

    n_rel : int, default=3
        Number of edge types, each with its own ``W_r``.
    """

    def __init__(self, d: int, n_rel: int = 3):
        super().__init__()
        self.w_rel = nn.Parameter(torch.empty(n_rel, d, d))
        for r in range(n_rel):
            nn.init.xavier_uniform_(self.w_rel[r])
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = _mlp(d, d, 2 * d)
        self.norm = nn.LayerNorm(d)

    def forward(self, h: torch.Tensor, e: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h : Tensor of shape (B, H, d)
            Node states.

        e : Tensor of shape (B, R, H, H, d)
            Edge embeddings, ``[b, r, target, source]``.

        adj : Tensor of shape (B, R, H, H), bool
            Edges used for message passing.

        Returns
        -------
        Tensor of shape (B, H, d)
        """
        msg = F.relu(h[:, None, None, :, :] + e)  # message from every source to every target
        msg = (msg * adj[..., None].to(msg.dtype)).sum(dim=3)  # (B, R, H, d): sum over the sources of each type
        m = torch.einsum("brhd,rde->bhe", msg, self.w_rel)
        return self.norm(h + self.mlp((1 + self.eps) * h + m))


class NBFLayer(nn.Module):
    """One layer of the source-conditioned (NBFNet-style) pair decoder.

    Messages are multiplicative, ``s_u * W_r e_uv``, which composes edge information along a path the way a
    generalized Bellman-Ford iteration does; sum and max aggregation are both kept (max helps shortest-path-like
    quantities), and the source marker ``boundary`` is re-injected in every layer so it is not washed out.

    Parameters
    ----------
    d : int
        Hidden size.

    n_rel : int, default=1
        Number of edge types (1 for symmetric edges).
    """

    def __init__(self, d: int, n_rel: int = 1):
        super().__init__()
        self.edge_proj = nn.ModuleList(nn.Linear(d, d) for _ in range(n_rel))
        self.update = _mlp(3 * d, d, 2 * d)
        self.norm = nn.LayerNorm(d)

    def forward(self, s: torch.Tensor, e: torch.Tensor, adj: torch.Tensor, boundary: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        s : Tensor of shape (S, H, d)
            Node states, one graph copy per source.

        e : Tensor of shape (S, R, H, H, d)
            Edge embeddings, ``[s, r, target, source]``.

        adj : Tensor of shape (S, R, H, H), bool

        boundary : Tensor of shape (S, H, d)
            Source marker (query vector at the source, zero elsewhere).

        Returns
        -------
        Tensor of shape (S, H, d)
        """
        w = torch.stack([proj(e[:, r]) for r, proj in enumerate(self.edge_proj)], dim=1)
        msg = s[:, None, None, :, :] * w  # message from every source node u to every target v
        mask = adj[..., None]
        m_sum = (msg * mask.to(msg.dtype)).sum(dim=(1, 3))
        m_max = msg.masked_fill(~mask, float("-inf")).amax(dim=(1, 3))
        m_max = torch.where(torch.isfinite(m_max), m_max, torch.zeros_like(m_max))  # nodes without neighbors
        return self.norm(s + self.update(torch.cat([s + boundary, m_sum, m_max], dim=-1)))


def symmetrize_edges(adj: torch.Tensor, edge_attr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric edge pairs: one edge type, direction carried only by the features (GNN.md, symmetric variant).

    Two connected nodes always exchange messages in both directions. The edge ``s -> t`` gets the 48-dim feature
    ``[x(s ~> t); x(t ~> s); x(s <-> t)]``: causal paths from the sender to the receiver, causal paths in the reverse
    direction, and confounding; blocks without such a relation are zero. The reverse edge ``t -> s`` has the first two
    blocks swapped, so the pair differs only in direction and feature.

    Parameters
    ----------
    adj : Tensor of shape (B, 3, H, H), bool
        Typed edges in ``[b, r, target, source]`` layout (after edge dropping).

    edge_attr : Tensor of shape (B, 3, H, H, 16)
        Typed projected edge vectors.

    Returns
    -------
    adj : Tensor of shape (B, 1, H, H), bool

    edge_attr : Tensor of shape (B, 1, H, H, 48)
    """
    # dropped edges must not leak through their features into a pair that stays connected by another relation
    attr = edge_attr * adj[..., None].to(edge_attr.dtype)
    # at [t, s]: ->  means s ~> t (forward), <-  means t ~> s (backward), <-> is symmetric
    sym_attr = torch.cat([attr[:, ET_PARENT], attr[:, ET_CHILD], attr[:, ET_CONF]], dim=-1)
    return adj.any(dim=1, keepdim=True), sym_attr[:, None]


EDGE_MODES = ("typed", "symmetric")


class DirGINE(nn.Module):
    """SCM-level encoder: node MLP + edge MLP + a stack of Dir-GINE layers.

    Parameters
    ----------
    d : int, default=64
        Hidden size, also the size of the SCM node representations.

    n_layers : int, default=4
        Number of message passing layers.

    edge_mode : {"typed", "symmetric"}, default="typed"
        ``typed``: three edge types (``->``, ``<-``, ``<->``) with their own ``W_r`` and the 32-dim direction-swapped
        edge input. ``symmetric``: every connected pair is one pair of edges of a single type, direction and relation
        are only in the 48-dim edge features (see ``symmetrize_edges``).

    node_dim : int, default=NODE_DIM
        Size of the SCM node input vectors (smaller for the inferable view, see ``_ssl.inferable_view``).

    edge_dim : int, default=EDGE_DIM
        Size of the per-type edge input vectors before direction expansion / symmetrization.
    """

    def __init__(
        self,
        d: int = 64,
        n_layers: int = 4,
        edge_mode: str = "typed",
        node_dim: int = NODE_DIM,
        edge_dim: int = EDGE_DIM,
    ):
        super().__init__()
        if edge_mode not in EDGE_MODES:
            raise ValueError(f"Unknown edge_mode {edge_mode!r}")
        self.d = d
        self.edge_mode = edge_mode
        symmetric = edge_mode == "symmetric"
        self.node_mlp = _mlp(node_dim, d)
        self.edge_mlp = _mlp((3 if symmetric else 2) * edge_dim, d)
        self.layers = nn.ModuleList(DirGINELayer(d, n_rel=1 if symmetric else 3) for _ in range(n_layers))

    def embed_edges(self, edge_attr: torch.Tensor) -> torch.Tensor:
        if self.edge_mode == "symmetric":
            return self.edge_mlp(edge_attr)
        return self.edge_mlp(expand_edge_direction(edge_attr))

    def forward(
        self, node_s: torch.Tensor, adj: torch.Tensor, edge_attr: torch.Tensor, return_edges: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        node_s : Tensor of shape (B, H, 17)
            SCM node vectors.

        adj : Tensor of shape (B, 3, H, H), bool
            Edges in ``[b, r, target, source]`` layout.

        edge_attr : Tensor of shape (B, 3, H, H, 16)
            Projected edge vectors.

        return_edges : bool, default=False
            Also return the edge embeddings and the adjacency the layers used (reused by the path decoder of the
            SSL).

        Returns
        -------
        h : Tensor of shape (B, H, d)
            SCM node representations.

        e : Tensor of shape (B, R, H, H, d)
            Edge embeddings, only if ``return_edges`` (R = 1 for symmetric edges, 3 for typed edges).

        adj : Tensor of shape (B, R, H, H), bool
            Adjacency used by the layers, only if ``return_edges``.
        """
        if self.edge_mode == "symmetric":
            adj, edge_attr = symmetrize_edges(adj, edge_attr)
        h = self.node_mlp(node_s)
        e = self.embed_edges(edge_attr)
        for layer in self.layers:
            h = layer(h, e, adj)
        return (h, e, adj) if return_edges else h
