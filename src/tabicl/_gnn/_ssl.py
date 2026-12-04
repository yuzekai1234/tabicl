"""Self-supervised pretraining of the SCM-level GNN (docs/delevopment/GNN.md, section 2).

Each step drops a share of the projected edges and optimizes

- a node task (plain autoencoder): reconstruct every SCM node's own vector from its representation. Node mechanisms
  are sampled independently of the neighbors in the generator, so a masked (GraphMAE) variant cannot predict them from
  the context; this task only keeps the node's own information in its representation;
- a pair task (MaskGAE): from the encoder output of two nodes, recover how they are connected in the full DAG, the
  path / common-ancestor distance, the function types on the connecting paths, and the dropped edges. This task
  carries the structural signal, it cannot be solved by copying a node's own input.

The pair targets do not use the causal direction: TabICL only sees the joint distribution of the columns, in which
"a causes b" and "b causes a" are not distinguishable, so the representation should not spend capacity on it. A pair
is connected by a causal path (in either direction), only confounded, or independent; distances and path functions
are taken over the direction in which a path exists, and the pair decoder is symmetric in its two nodes.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from tabicl.prior.graph_lib._encoding import (
    ET_CHILD,
    ET_CONF,
    ET_PARENT,
    N_MECH,
    N_MERGE,
    NODE_CAT_SHARE,
    NODE_FUNC,
    NODE_IS_ROOT,
    NODE_MERGE,
    NODE_N_COLS,
    REL_B_ANC,
)

from ._model import DirGINE, DirGINELayer, _mlp

# undirected relation of a node pair, merged from the directed REL_TYPES of the encoding
PAIR_REL_TYPES = ["causal_path", "confounded_only", "independent"]

# hop counts are classified into buckets; longer distances share the last bucket
N_DIST_BUCKETS = 6  # length of the shortest causal path in either direction: 1, 2, ..., 5, >= 6
N_ANC_BUCKETS = 7  # common-ancestor distance 2, 3, ..., 7, >= 8 (each side is at least one hop)

# node head output layout: root (1), [#columns, categorical share] (2), merge (5), function (8)
_HEAD_ROOT = 0
_HEAD_COLS = slice(1, 3)
_HEAD_MERGE = slice(3, 3 + N_MERGE)
_HEAD_FUNC = slice(3 + N_MERGE, 3 + N_MECH)
_NODE_HEAD_DIM = 3 + N_MECH


def _mean_or_zero(x: torch.Tensor) -> torch.Tensor:
    return x.mean() if x.numel() > 0 else x.sum()


def _acc(logits: torch.Tensor, target: torch.Tensor) -> float:
    return (logits.argmax(-1) == target).float().mean().item() if target.numel() > 0 else float("nan")


def symmetric_pair_targets(batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Direction-free pair targets from the directed ones stored in the encoding.

    Returns
    -------
    rel : (B, H, H) long
        Index into ``PAIR_REL_TYPES`` (-1 on the diagonal and padding).

    dist : (B, H, H) long
        Shortest causal path length between the two nodes in whichever direction exists, 0 if none.

    fn : (B, H, H, 13) float
        Merge / function types seen on the causal paths between the two nodes (a DAG has paths in one direction
        only, so this is the union of both directions).
    """
    rel = batch["pair_rel"]
    sym_rel = torch.where(rel <= REL_B_ANC, torch.zeros_like(rel), rel - 1)  # both ancestor classes -> causal_path
    sym_rel = torch.where(rel < 0, rel, sym_rel)
    dist = torch.maximum(batch["pair_dir"], batch["pair_dir"].transpose(1, 2))
    fn = torch.maximum(batch["pair_fn"], batch["pair_fn"].transpose(1, 2))
    return sym_rel, dist, fn


class GraphSSL(nn.Module):
    """Dir-GINE encoder together with the edge dropping and the heads of the self-supervised tasks.

    Parameters
    ----------
    d : int, default=64
        Hidden size.

    n_layers : int, default=4
        Number of Dir-GINE layers of the encoder.

    p_edge : float, default=0.25
        Share of projected edges dropped from message passing (a ``->`` edge is dropped together with its ``<-``).

    edge_mode : {"symmetric", "typed"}, default="symmetric"
        Edge representation of the encoder, see ``DirGINE``. ``symmetric`` (default) does not treat the causal
        direction specially: every connected pair is one pair of edges, the two directions only differ in features.

    path_layers : int, default=0
        Layers of the source-conditioned path decoder (0 disables it). The path functions of a pair are a pairwise
        quantity: from two node vectors alone the decoder cannot tell which of the functions summed into ``h_b``
        came from ``a``, nor compose paths through observed nodes. The path decoder marks a source node ``a`` with a
        learned query and passes messages again (NBFNet style), so the state of ``b`` describes the paths between
        ``a`` and ``b`` and predicts their functions.

    n_path_sources : int, default=4
        Source nodes per graph for the path decoder during training (all nodes in eval mode).
    """

    def __init__(
        self,
        d: int = 64,
        n_layers: int = 4,
        p_edge: float = 0.25,
        edge_mode: str = "symmetric",
        path_layers: int = 0,
        n_path_sources: int = 4,
    ):
        super().__init__()
        self.p_edge = p_edge
        self.n_path_sources = n_path_sources
        self.encoder = DirGINE(d, n_layers, edge_mode=edge_mode)
        if path_layers > 0:
            n_rel = 1 if edge_mode == "symmetric" else 3
            self.path_query = nn.Parameter(torch.randn(d) * 0.1)  # marks the source node
            self.path_layers = nn.ModuleList(DirGINELayer(d, n_rel=n_rel) for _ in range(path_layers))
            self.path_head = nn.Linear(d, N_MECH)  # functions on the causal paths between source and node
        else:
            self.path_layers = None
        self.node_head = _mlp(d, _NODE_HEAD_DIM)
        self.pair_mlp = _mlp(3 * d, d, 2 * d)
        self.rel_head = nn.Linear(d, len(PAIR_REL_TYPES))
        self.dist_head = nn.Linear(d, N_DIST_BUCKETS)
        self.anc_head = nn.Linear(d, N_ANC_BUCKETS)
        self.fn_head = nn.Linear(d, N_MECH)
        self.link_head = nn.Linear(d, 2)  # causal edge (either direction), confounding edge

    # ---- corruption

    def _drop_edges(self, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, H, _ = adj.shape
        drop_par = (torch.rand(B, H, H, device=adj.device) < self.p_edge) & adj[:, ET_PARENT]
        r = torch.triu(torch.rand(B, H, H, device=adj.device), diagonal=1)
        r = r + r.transpose(1, 2)
        drop_conf = (r < self.p_edge) & adj[:, ET_CONF]
        adj_in = adj.clone()
        adj_in[:, ET_PARENT] &= ~drop_par
        adj_in[:, ET_CHILD] &= ~drop_par.transpose(1, 2)
        adj_in[:, ET_CONF] &= ~drop_conf
        return adj_in, drop_par, drop_conf

    # ---- losses

    def _node_loss(
        self, out: torch.Tensor, node_s: torch.Tensor, node_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Reconstruction of every valid node's own vector (whether Y is hosted is an input, so it is not a target)."""
        o, s = out[node_mask], node_s[node_mask]
        loss = F.binary_cross_entropy_with_logits(o[:, _HEAD_ROOT], s[:, NODE_IS_ROOT])
        loss = loss + _mean_or_zero((o[:, _HEAD_COLS] - s[:, [NODE_N_COLS, NODE_CAT_SHARE]]).pow(2))
        non_root = s[:, NODE_IS_ROOT] < 0.5
        merge_target = s[non_root, NODE_MERGE].argmax(-1)
        func_target = (s[non_root, NODE_FUNC] > 0).float()
        if non_root.any():
            loss = loss + F.cross_entropy(o[non_root, _HEAD_MERGE], merge_target)
            loss = loss + F.binary_cross_entropy_with_logits(o[non_root, _HEAD_FUNC], func_target)
        metrics = {
            "node/root_acc": ((o[:, _HEAD_ROOT] > 0) == (s[:, NODE_IS_ROOT] > 0.5)).float().mean().item(),
            "node/merge_acc": _acc(o[non_root, _HEAD_MERGE], merge_target),
            "node/func_bit_acc": ((o[non_root, _HEAD_FUNC] > 0) == (func_target > 0.5)).float().mean().item()
            if non_root.any()
            else float("nan"),
        }
        return loss, metrics

    def pair_repr(self, h: torch.Tensor) -> torch.Tensor:
        """Symmetric representation of every node pair, shape (B, H, H, d): swapping the two nodes gives the same."""
        H = h.shape[1]
        ha, hb = h[:, :, None].expand(-1, -1, H, -1), h[:, None, :].expand(-1, H, -1, -1)
        return self.pair_mlp(torch.cat([ha + hb, ha * hb, (ha - hb).abs()], dim=-1))

    def _pair_loss(
        self,
        h: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        drop_par: torch.Tensor,
        drop_conf: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        H = h.shape[1]
        z = self.pair_repr(h)
        rel, dist, fn = symmetric_pair_targets(batch)
        # all targets are symmetric, so each unordered pair is used once
        upper = torch.triu(torch.ones(H, H, dtype=torch.bool, device=h.device), diagonal=1)
        valid = (rel >= 0) & upper

        counts = torch.bincount(rel[valid], minlength=len(PAIR_REL_TYPES)).float()
        weight = counts.sum() / (len(PAIR_REL_TYPES) * counts.clamp(min=1))  # inverse frequency
        rel_logits = self.rel_head(z[valid])
        loss = F.cross_entropy(rel_logits, rel[valid], weight=weight) if valid.any() else z.sum() * 0

        path = (dist > 0) & upper
        dist_target = dist[path].clamp(max=N_DIST_BUCKETS) - 1
        dist_logits = self.dist_head(z[path])
        fn_logits = self.fn_head(z[path])
        fn_target = fn[path]
        anc = (batch["pair_anc"] > 0) & upper
        anc_target = batch["pair_anc"][anc].clamp(max=N_ANC_BUCKETS + 1) - 2
        anc_logits = self.anc_head(z[anc])
        if path.any():
            loss = loss + F.cross_entropy(dist_logits, dist_target)
            loss = loss + F.binary_cross_entropy_with_logits(fn_logits, fn_target)
        if anc.any():
            loss = loss + F.cross_entropy(anc_logits, anc_target)

        # dropped edges vs. as many node pairs without any edge
        adj = batch["adj"]
        causal_edge = adj[:, ET_PARENT] | adj[:, ET_PARENT].transpose(1, 2)
        dropped = (drop_par | drop_par.transpose(1, 2) | drop_conf) & valid
        no_edge = ~(causal_edge | adj[:, ET_CONF]) & valid
        p_neg = dropped.sum() / no_edge.sum().clamp(min=1)
        cand = dropped | (no_edge & (torch.rand_like(z[..., 0]) < p_neg))
        link_target = torch.stack([causal_edge, adj[:, ET_CONF]], dim=-1).float()[cand]
        link_logits = self.link_head(z[cand])
        if cand.any():
            loss = loss + F.binary_cross_entropy_with_logits(link_logits, link_target)

        rel_pred = rel_logits.argmax(-1)
        per_class = [(rel_pred[rel[valid] == c] == c).float().mean() for c in range(len(PAIR_REL_TYPES))]
        per_class = [a.item() for a in per_class if not torch.isnan(a)]
        fn_correct = (fn_logits > 0) == (fn_target > 0.5)
        nan = float("nan")
        metrics = {
            "pair/rel_acc": _acc(rel_logits, rel[valid]),
            "pair/rel_balanced_acc": sum(per_class) / max(len(per_class), 1),
            "pair/dist_acc": _acc(dist_logits, dist_target),
            "pair/anc_acc": _acc(anc_logits, anc_target),
            "pair/fn_bit_acc": fn_correct.float().mean().item() if path.any() else nan,
            "pair/fn_exact": fn_correct.all(-1).float().mean().item() if path.any() else nan,
            "pair/link_acc": ((link_logits > 0) == (link_target > 0.5)).all(-1).float().mean().item()
            if cand.any()
            else nan,
        }
        return loss, metrics

    # ---- source-conditioned path decoder

    def _sources(self, node_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """(graph, node) indices of the source nodes: a random subset per graph in training, all nodes in eval."""
        keep = node_mask
        if self.training:
            score = torch.rand(node_mask.shape, device=node_mask.device).masked_fill(~node_mask, -1.0)
            keep = node_mask & (score.argsort(1, descending=True).argsort(1) < self.n_path_sources)
        return keep.nonzero(as_tuple=True)

    def path_states(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        adj: torch.Tensor,
        src_b: torch.Tensor,
        src_a: torch.Tensor,
    ) -> torch.Tensor:
        """Node states conditioned on a source node, shape (S, H, d) for S sources.

        The node representations ``h`` are the starting point, the source gets the query vector added, and a few
        more message passing layers propagate "where the source is" along the edges, so the state of node ``v``
        describes the paths between the source and ``v``. ``e`` and ``adj`` are the ones the encoder used.
        """
        s = h[src_b].clone()
        s[torch.arange(len(src_b), device=h.device), src_a] += self.path_query
        e, adj = e[src_b], adj[src_b]
        for layer in self.path_layers:
            s = layer(s, e, adj)
        return s

    def _path_loss(
        self, h: torch.Tensor, e: torch.Tensor, adj: torch.Tensor, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        src_b, src_a = self._sources(batch["node_mask"])
        s = self.path_states(h, e, adj, src_b, src_a)
        _, dist, fn = symmetric_pair_targets(batch)
        path = dist[src_b, src_a] > 0  # (S, H): nodes joined to the source by a causal path
        target = fn[src_b, src_a][path]
        logits = self.path_head(s)[path]
        if len(target) == 0:
            return s.sum() * 0, {"path/fn_bit_acc": float("nan"), "path/fn_exact": float("nan")}
        loss = F.binary_cross_entropy_with_logits(logits, target)
        correct = (logits > 0) == (target > 0.5)
        metrics = {
            "path/fn_bit_acc": correct.float().mean().item(),
            "path/fn_exact": correct.all(-1).float().mean().item(),
        }
        return loss, metrics

    # ---- forward

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Drops edges, runs the encoder, and returns the total SSL loss and metrics."""
        adj_in, drop_par, drop_conf = self._drop_edges(batch["adj"])
        h, e, adj_used = self.encoder(batch["node_s"], adj_in, batch["edge_attr"], return_edges=True)
        node_loss, node_metrics = self._node_loss(self.node_head(h), batch["node_s"], batch["node_mask"])
        pair_loss, pair_metrics = self._pair_loss(h, batch, drop_par, drop_conf)
        loss = node_loss + pair_loss
        metrics = {"loss_node": node_loss.item(), "loss_pair": pair_loss.item()}
        if self.path_layers is not None:
            path_loss, path_metrics = self._path_loss(h, e, adj_used, batch)
            loss = loss + path_loss
            metrics = {**metrics, "loss_path": path_loss.item(), **path_metrics}
        return loss, {"loss": loss.item(), **metrics, **node_metrics, **pair_metrics}

    @torch.no_grad()
    def embed(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """SCM node representations of the uncorrupted graphs, shape (B, H, d)."""
        return self.encoder(batch["node_s"], batch["adj"], batch["edge_attr"])
