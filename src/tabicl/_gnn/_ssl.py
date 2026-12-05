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

from ._model import DirGINE, NBFLayer, _mlp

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

    nbf_layers : int, default=0
        Layers of the source-conditioned pair decoder (0: decode pairs from the two node vectors only). Every pair
        target is a pairwise quantity of the input graph; from two node vectors alone the decoder cannot tell which
        of the messages summed into ``h_b`` came from ``a``, nor compose paths through other observed nodes. With
        ``nbf_layers > 0`` every node in turn becomes the source: it is marked with a learned query and messages are
        passed again with ``NBFLayer`` (NBFNet style), so the state of ``b`` under source ``a`` describes the paths
        between ``a`` and ``b``. All pair heads then read both directions of these states plus the node vectors.

    clean_view : bool, default=False
        Learn the node and pair targets (defined on the full graph) on the uncorrupted graph and only the
        dropped-edge prediction on the graph with dropped edges, at the cost of a second encoder pass. Without it
        every target sees the corrupted graph, whose missing edges make the full-graph targets partly unknowable.

    loss_weights : tuple of float, default=(1.0, 1.0, 1.0)
        Weights of the node, pair and dropped-edge losses (e.g. (0, 0, 1) trains only the dropped-edge prediction).

    hard_negatives : bool, default=False
        Sample the training negatives of the dropped-edge prediction with the same near / far mix as the dropped
        edges (whose ends mostly stay within 2 hops), instead of uniformly.

    link_mlp : bool, default=False
        Use a 2-layer MLP instead of a linear layer as the dropped-edge head.

    p_edge_jitter : float, default=0.0
        In training, draw the share of dropped edges per graph uniformly from ``p_edge +- p_edge_jitter``.

    link_refine : int, default=0
        Refinement rounds of the dropped-edge prediction. Each round scores all pairs, then corrects every pair's
        logits from how many edges its two ends already get from the other pairs, so candidates can explain each
        other away (a node missing one edge with several plausible partners).

    transe_layers : int, default=0
        If > 0, a separate TransE-style edge module: its own encoder with this many layers on the graph with dropped
        edges, one relation vector ``r`` per edge type and the score ``gamma - scale * min(|h_a + r - h_b|,
        |h_b + r - h_a|)`` (the min keeps it direction-free), added to the dropped-edge logits.
    """

    def __init__(
        self,
        d: int = 64,
        n_layers: int = 4,
        p_edge: float = 0.25,
        edge_mode: str = "symmetric",
        nbf_layers: int = 0,
        clean_view: bool = False,
        loss_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
        hard_negatives: bool = False,
        link_mlp: bool = False,
        p_edge_jitter: float = 0.0,
        link_refine: int = 0,
        transe_layers: int = 0,
    ):
        super().__init__()
        self.p_edge = p_edge
        self.clean_view = clean_view
        self.loss_weights = loss_weights
        self.hard_negatives = hard_negatives
        self.p_edge_jitter = p_edge_jitter
        self.encoder = DirGINE(d, n_layers, edge_mode=edge_mode)
        if nbf_layers > 0:
            n_rel = 1 if edge_mode == "symmetric" else 3
            self.nbf_query = nn.Parameter(torch.randn(d) * 0.1)  # marks the source node
            self.nbf_layers = nn.ModuleList(NBFLayer(d, n_rel=n_rel) for _ in range(nbf_layers))
            pair_in = 4 * d
        else:
            self.nbf_layers = None
            pair_in = 3 * d
        self.node_head = _mlp(d, _NODE_HEAD_DIM)
        self.pair_mlp = _mlp(pair_in, d, 2 * d)
        self.rel_head = nn.Linear(d, len(PAIR_REL_TYPES))
        self.dist_head = nn.Linear(d, N_DIST_BUCKETS)
        self.anc_head = nn.Linear(d, N_ANC_BUCKETS)
        self.fn_head = nn.Linear(d, N_MECH)
        # causal edge (either direction), confounding edge
        self.link_head = _mlp(d, 2, 2 * d) if link_mlp else nn.Linear(d, 2)
        # input: pair representation, current logits, and per channel the sum and product of the edge mass the two
        # ends get from all other pairs (symmetric in the two ends)
        self.link_refine = nn.ModuleList(_mlp(d + 6, 2, d) for _ in range(link_refine))
        if transe_layers > 0:
            self.transe_encoder = DirGINE(d, transe_layers, edge_mode=edge_mode)
            self.transe_rel = nn.Parameter(torch.randn(2, d) * 0.1)  # causal edge, confounding edge
            self.transe_gamma = nn.Parameter(torch.zeros(2))
            self.transe_scale = nn.Parameter(torch.ones(2))
        else:
            self.transe_encoder = None

    # ---- corruption

    def _drop_edges(self, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, _, H, _ = adj.shape
        p = torch.full((B, 1, 1), self.p_edge, device=adj.device)
        if self.training and self.p_edge_jitter > 0:
            # a different share of missing edges per graph, so the dropped-edge task sees varied corruption
            p = p + (torch.rand_like(p) * 2 - 1) * self.p_edge_jitter
        drop_par = (torch.rand(B, H, H, device=adj.device) < p) & adj[:, ET_PARENT]
        r = torch.triu(torch.rand(B, H, H, device=adj.device), diagonal=1)
        r = r + r.transpose(1, 2)
        drop_conf = (r < p) & adj[:, ET_CONF]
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

    def nbf_states(
        self, h: torch.Tensor, e: torch.Tensor, adj: torch.Tensor, node_mask: torch.Tensor
    ) -> torch.Tensor:
        """Source-conditioned node states for every source, shape (B, H, H, d): ``[b, a, v]`` is node ``v`` seen
        from source ``a`` (zero for padded sources). ``e`` and ``adj`` are the ones the encoder used."""
        B, H, d = h.shape
        src_b, src_a = node_mask.nonzero(as_tuple=True)
        boundary = torch.zeros(len(src_b), H, d, device=h.device, dtype=h.dtype)
        boundary[torch.arange(len(src_b), device=h.device), src_a] = self.nbf_query.to(h.dtype)
        s = h[src_b] + boundary
        e, adj = e[src_b], adj[src_b]
        for layer in self.nbf_layers:
            s = layer(s, e, adj, boundary)
        out = h.new_zeros(B, H, H, d)
        out[src_b, src_a] = s.to(out.dtype)
        return out

    def pair_repr(
        self,
        h: torch.Tensor,
        e: torch.Tensor | None = None,
        adj: torch.Tensor | None = None,
        node_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Symmetric representation of every node pair, shape (B, H, H, d): swapping the two nodes gives the same.

        Without the NBF decoder it is built from the two node vectors; with it, from the states of each node seen from
        the other (both directions, so the representation stays direction-free) plus the node vectors.
        """
        H = h.shape[1]
        ha, hb = h[:, :, None].expand(-1, -1, H, -1), h[:, None, :].expand(-1, H, -1, -1)
        if self.nbf_layers is None:
            return self.pair_mlp(torch.cat([ha + hb, ha * hb, (ha - hb).abs()], dim=-1))
        p = self.nbf_states(h, e, adj, node_mask)
        pt = p.transpose(1, 2)
        return self.pair_mlp(torch.cat([p + pt, p * pt, ha + hb, ha * hb], dim=-1))

    @staticmethod
    def _valid_pairs(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Unordered valid node pairs (a < b); all pair targets are symmetric, so each pair is used once."""
        rel = batch["pair_rel"]
        H = rel.shape[1]
        upper = torch.triu(torch.ones(H, H, dtype=torch.bool, device=rel.device), diagonal=1)
        return (rel >= 0) & upper

    def _pair_loss(self, z: torch.Tensor, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Relation, path distance, common-ancestor distance and path functions, all defined on the full graph."""
        rel, dist, fn = symmetric_pair_targets(batch)
        valid = self._valid_pairs(batch)
        upper = torch.triu(torch.ones_like(valid[0]), diagonal=1)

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
        }
        return loss, metrics

    def _link_loss(
        self,
        z: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        drop_par: torch.Tensor,
        drop_conf: torch.Tensor,
        adj_in: torch.Tensor,
        extra_logits: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Dropped edges vs. as many node pairs without any edge; ``z`` must come from the graph with dropped edges.

        ``extra_logits`` (B, H, H, 2), e.g. from the TransE module, is added to the link head's logits.
        """
        valid = self._valid_pairs(batch)
        adj = batch["adj"]
        causal_edge = adj[:, ET_PARENT] | adj[:, ET_PARENT].transpose(1, 2)
        dropped = (drop_par | drop_par.transpose(1, 2) | drop_conf) & valid
        no_edge = ~(causal_edge | adj[:, ET_CONF]) & valid
        # how much evidence is left: pairs still within 2 hops of each other in the graph with dropped edges
        a = adj_in.any(1)
        a = a | a.transpose(1, 2)
        near_all = a | (a.float() @ a.float() > 0)
        r = torch.rand_like(z[..., 0])
        if self.training and self.hard_negatives:
            # almost all dropped edges leave their ends close, while random negatives are mostly far apart and easy;
            # match the near / far mix of the negatives to the positives (evaluation keeps random negatives)
            p_near = (dropped & near_all).sum() / (no_edge & near_all).sum().clamp(min=1)
            p_far = (dropped & ~near_all).sum() / (no_edge & ~near_all).sum().clamp(min=1)
            keep_neg = torch.where(near_all, r < p_near, r < p_far)
        else:
            keep_neg = r < dropped.sum() / no_edge.sum().clamp(min=1)
        cand = dropped | (no_edge & keep_neg)
        link_target = torch.stack([causal_edge, adj[:, ET_CONF]], dim=-1).float()[cand]
        if not cand.any():
            nan = float("nan")
            return z.sum() * 0, {"pair/link_acc": nan, "link/dropped_acc": nan, "link/no_edge_acc": nan}
        if len(self.link_refine) == 0:
            link_logits = self.link_head(z[cand])
            if extra_logits is not None:
                link_logits = link_logits + extra_logits[cand]
            loss = F.binary_cross_entropy_with_logits(link_logits, link_target)
        else:
            # score every pair, then let each round see how much edge mass the two ends already get elsewhere;
            # every round is supervised (on the same candidate pairs)
            logits = self.link_head(z)
            if extra_logits is not None:
                logits = logits + extra_logits
            vf = (valid | valid.transpose(1, 2)).to(logits.dtype)[..., None]  # z is symmetric, so are the logits
            loss = F.binary_cross_entropy_with_logits(logits[cand], link_target)
            for refine in self.link_refine:
                prob = torch.sigmoid(logits) * vf
                row = prob.sum(2, keepdim=True)
                ra, rb = row - prob, row.transpose(1, 2) - prob
                logits = logits + refine(torch.cat([z, logits, ra + rb, ra * rb], dim=-1))
                loss = loss + F.binary_cross_entropy_with_logits(logits[cand], link_target)
            loss = loss / (len(self.link_refine) + 1)
            link_logits = logits[cand]
        right = ((link_logits > 0) == (link_target > 0.5)).all(-1)
        pos = dropped[cand]
        near = near_all[cand]

        def _rate(m: torch.Tensor, ok: torch.Tensor = right) -> float:
            return ok[m].float().mean().item() if m.any() else float("nan")

        # existence only (any edge vs none) and the pairs that keep an edge of the other type after dropping
        exist_right = (link_logits > 0).any(-1) == (link_target > 0.5).any(-1)
        kept = a[cand]
        gone_causal = pos & ~kept & (link_target[:, 0] > 0.5)
        gone_conf = pos & ~kept & (link_target[:, 1] > 0.5)
        # direct DAG edge (shortest latent path of 1 hop) vs. a causal edge mediated by latent nodes
        direct = adj[:, ET_PARENT] & (batch["edge_attr"][:, ET_PARENT, ..., N_MECH + 1] < 1.5)
        gone_direct = gone_causal & (direct | direct.transpose(1, 2))[cand]
        metrics = {
            "link/exist_acc": _rate(torch.ones_like(pos), exist_right),
            "link/dropped_exist_acc": _rate(pos, exist_right),
            "link/no_edge_exist_acc": _rate(~pos, exist_right),
            "link/dropped_kept_share": (pos & kept).sum().item() / max(pos.sum().item(), 1),
            "link/dropped_kept_acc": _rate(pos & kept),
            "link/dropped_gone_acc": _rate(pos & ~kept),
            # which relation the pairs that lose all edges had (a pair can have both)
            "link/gone_causal_share": gone_causal.sum().item() / max((pos & ~kept).sum().item(), 1),
            "link/gone_causal_acc": _rate(gone_causal),
            "link/gone_conf_acc": _rate(gone_conf),
            "link/gone_direct_share": gone_direct.sum().item() / max(gone_causal.sum().item(), 1),
            "link/gone_direct_acc": _rate(gone_direct),
            "link/gone_mediated_acc": _rate(gone_causal & ~gone_direct),
            "pair/link_acc": right.float().mean().item(),
            "link/dropped_acc": _rate(pos),
            "link/no_edge_acc": _rate(~pos),
            "link/dropped_near_acc": _rate(pos & near),
            "link/dropped_far_acc": _rate(pos & ~near),
            "link/dropped_far_share": (pos & ~near).sum().item() / max(pos.sum().item(), 1),
            "link/no_edge_near_acc": _rate(~pos & near),
            "link/no_edge_far_acc": _rate(~pos & ~near),
        }
        return loss, metrics

    # ---- forward

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Drops edges, runs the encoder, and returns the total SSL loss and metrics.

        With ``clean_view`` the encoder runs twice: the node and pair targets, which are defined on the full graph,
        are learned on the uncorrupted graph, and only the dropped-edge prediction uses the corrupted one.
        """
        adj_in, drop_par, drop_conf = self._drop_edges(batch["adj"])
        h, e, adj_used = self.encoder(batch["node_s"], adj_in, batch["edge_attr"], return_edges=True)
        z_drop = self.pair_repr(h, e, adj_used, batch["node_mask"])
        if self.clean_view:
            h, e, adj_used = self.encoder(batch["node_s"], batch["adj"], batch["edge_attr"], return_edges=True)
            z = self.pair_repr(h, e, adj_used, batch["node_mask"])
        else:
            z = z_drop
        node_loss, node_metrics = self._node_loss(self.node_head(h), batch["node_s"], batch["node_mask"])
        pair_loss, pair_metrics = self._pair_loss(z, batch)
        transe = None
        if self.transe_encoder is not None:
            ht = self.transe_encoder(batch["node_s"], adj_in, batch["edge_attr"])
            # (B, H, H, 2): distance of h_b from h_a translated by each relation vector
            diff = ht[:, :, None, None, :] + self.transe_rel - ht[:, None, :, None, :]
            dist = diff.float().norm(dim=-1)
            dist = torch.minimum(dist, dist.transpose(1, 2))  # either direction, so the score is symmetric
            transe = self.transe_gamma - self.transe_scale * dist
        link_loss, link_metrics = self._link_loss(z_drop, batch, drop_par, drop_conf, adj_in, transe)
        w_node, w_pair, w_link = self.loss_weights
        loss = w_node * node_loss + w_pair * pair_loss + w_link * link_loss
        metrics = {
            "loss": loss.item(),
            "loss_node": node_loss.item(),
            "loss_pair": pair_loss.item(),
            "loss_link": link_loss.item(),
        }
        return loss, {**metrics, **node_metrics, **pair_metrics, **link_metrics}

    @torch.no_grad()
    def pair_repr_full(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Pair representations of the uncorrupted graphs (used by the analysis), shape (B, H, H, d)."""
        h, e, adj = self.encoder(batch["node_s"], batch["adj"], batch["edge_attr"], return_edges=True)
        return self.pair_repr(h, e, adj, batch["node_mask"])

    @torch.no_grad()
    def embed(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """SCM node representations of the uncorrupted graphs, shape (B, H, d)."""
        return self.encoder(batch["node_s"], batch["adj"], batch["edge_attr"])
