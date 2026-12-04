"""Direction-aware GINE (Dir-GINE) on dense SCM-level graphs (docs/delevopment/GNN.md, section 1).

Graphs are dense and padded (see ``_data.collate_graphs``): node tensors are ``(B, H, d)`` and edge tensors
``(B, 3, H, H, ...)`` indexed ``[b, r, target, source]``. With at most 32 nodes per graph this is cheaper and much
simpler than sparse message passing, and needs no PyG.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from tabicl.prior.graph_lib._encoding import EDGE_DIM, ET_CHILD, ET_PARENT, NODE_DIM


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


class DirGINE(nn.Module):
    """SCM-level encoder: node MLP + edge MLP + a stack of Dir-GINE layers.

    Parameters
    ----------
    d : int, default=64
        Hidden size, also the size of the SCM node representations.

    n_layers : int, default=4
        Number of message passing layers.
    """

    def __init__(self, d: int = 64, n_layers: int = 4):
        super().__init__()
        self.d = d
        self.node_mlp = _mlp(NODE_DIM, d)
        self.edge_mlp = _mlp(2 * EDGE_DIM, d)
        self.layers = nn.ModuleList(DirGINELayer(d) for _ in range(n_layers))
        self.mask_token = nn.Parameter(torch.zeros(d))  # [MASK] for the masked node SSL task

    def embed_edges(self, edge_attr: torch.Tensor) -> torch.Tensor:
        return self.edge_mlp(expand_edge_direction(edge_attr))

    def forward(
        self,
        node_s: torch.Tensor,
        adj: torch.Tensor,
        edge_attr: torch.Tensor,
        masked: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        node_s : Tensor of shape (B, H, 17)
            SCM node vectors.

        adj : Tensor of shape (B, 3, H, H), bool
            Edges in ``[b, r, target, source]`` layout.

        edge_attr : Tensor of shape (B, 3, H, H, 16)
            Projected edge vectors.

        masked : Tensor of shape (B, H), bool, optional
            Nodes whose input is replaced by the ``[MASK]`` token.

        Returns
        -------
        h : Tensor of shape (B, H, d)
            SCM node representations.

        e : Tensor of shape (B, 3, H, H, d)
            Edge embeddings (reused by the SSL decoder).
        """
        h = self.node_mlp(node_s)
        if masked is not None:
            h = torch.where(masked[..., None], self.mask_token.to(h.dtype), h)
        e = self.embed_edges(edge_attr)
        for layer in self.layers:
            h = layer(h, e, adj)
        return h, e
