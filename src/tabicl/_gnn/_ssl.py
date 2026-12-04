"""Self-supervised pretraining of the SCM-level GNN (docs/delevopment/GNN.md, section 2).

Each step corrupts the input graph twice (masked nodes, dropped edges) and optimizes

- a node task (GraphMAE): reconstruct the vector of masked SCM nodes with a re-mask decoder, and find the node that
  hosts Y among the masked ones;
- a pair task (MaskGAE): from the encoder output of two nodes, recover their causal relation in the full DAG, the
  directed / common-ancestor distance, the function types on the connecting paths, and the dropped edges.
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
    N_FUNC,
    N_MECH,
    N_MERGE,
    NODE_CAT_SHARE,
    NODE_FUNC,
    NODE_IS_ROOT,
    NODE_IS_Y,
    NODE_MERGE,
    NODE_N_COLS,
    REL_TYPES,
)

from ._model import DirGINE, DirGINELayer, _mlp

# hop counts are classified into buckets; longer distances share the last bucket
N_DIR_BUCKETS = 6  # directed distance 1, 2, ..., 5, >= 6
N_ANC_BUCKETS = 7  # common-ancestor distance 2, 3, ..., 7, >= 8 (each side is at least one hop)

# node head output layout: root (1), [#columns, categorical share] (2), merge (5), function (8), Y score (1)
_HEAD_ROOT = 0
_HEAD_COLS = slice(1, 3)
_HEAD_MERGE = slice(3, 3 + N_MERGE)
_HEAD_FUNC = slice(3 + N_MERGE, 3 + N_MECH)
_HEAD_Y = 3 + N_MECH
_NODE_HEAD_DIM = _HEAD_Y + 1


def _mean_or_zero(x: torch.Tensor) -> torch.Tensor:
    return x.mean() if x.numel() > 0 else x.sum()


def _acc(logits: torch.Tensor, target: torch.Tensor) -> float:
    return (logits.argmax(-1) == target).float().mean().item() if target.numel() > 0 else float("nan")


class GraphSSL(nn.Module):
    """Dir-GINE encoder together with the masks, decoder and heads of the self-supervised tasks.

    Parameters
    ----------
    d : int, default=64
        Hidden size.

    n_layers : int, default=4
        Number of Dir-GINE layers of the encoder.

    p_node : float, default=0.5
        Share of SCM nodes masked per graph (at least 2 nodes stay visible).

    p_edge : float, default=0.25
        Share of projected edges dropped from message passing (a ``->`` edge is dropped together with its ``<-``).
    """

    def __init__(self, d: int = 64, n_layers: int = 4, p_node: float = 0.5, p_edge: float = 0.25):
        super().__init__()
        self.p_node, self.p_edge = p_node, p_edge
        self.encoder = DirGINE(d, n_layers)
        self.dmask_token = nn.Parameter(torch.zeros(d))  # [DMASK] of the re-mask decoder
        self.decoder = DirGINELayer(d)
        self.node_head = _mlp(d, _NODE_HEAD_DIM)
        self.pair_mlp = _mlp(4 * d, d, 2 * d)
        self.rel_head = nn.Linear(d, len(REL_TYPES))
        self.dir_head = nn.Linear(d, N_DIR_BUCKETS)
        self.anc_head = nn.Linear(d, N_ANC_BUCKETS)
        self.fn_head = nn.Linear(d, N_MECH)
        self.link_head = nn.Linear(d, 3)  # a -> b, b -> a, a <-> b

    # ---- corruption

    def _mask_nodes(self, node_mask: torch.Tensor) -> torch.Tensor:
        n_valid = node_mask.sum(1)
        n_masked = torch.minimum((n_valid * self.p_node).round(), n_valid - 2).clamp(min=0)
        score = torch.rand(node_mask.shape, device=node_mask.device).masked_fill(~node_mask, 2.0)
        rank = score.argsort(1).argsort(1)
        return rank < n_masked[:, None]

    def _hide_masked_mechanisms(self, edge_attr: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        """Zeroes the 13 merge/function dims of the edges that carry a masked node's own mechanism.

        The last step of a path into node a is one of a's incoming edges, so ``->`` edges into a (and their ``<-``
        copies) and ``<->`` edges touching a would leak the target of the node task.
        """
        into = masked[:, :, None]  # target dim
        out_of = masked[:, None, :]  # source dim
        hide = torch.stack([into.expand_as(edge_attr[:, 0, ..., 0]), out_of.expand_as(edge_attr[:, 0, ..., 0]),
                            into | out_of], dim=1)
        keep = torch.ones_like(edge_attr)
        keep[..., :N_MECH] = (~hide)[..., None].to(edge_attr.dtype)
        return edge_attr * keep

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
        self, out: torch.Tensor, node_s: torch.Tensor, masked: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        o, s = out[masked], node_s[masked]
        loss = F.binary_cross_entropy_with_logits(o[:, _HEAD_ROOT], s[:, NODE_IS_ROOT]) if len(o) else o.sum()
        loss = loss + _mean_or_zero((o[:, _HEAD_COLS] - s[:, [NODE_N_COLS, NODE_CAT_SHARE]]).pow(2))
        non_root = s[:, NODE_IS_ROOT] < 0.5
        merge_target = s[non_root, NODE_MERGE].argmax(-1)
        func_target = (s[non_root, NODE_FUNC] > 0).float()
        if non_root.any():
            loss = loss + F.cross_entropy(o[non_root, _HEAD_MERGE], merge_target)
            loss = loss + F.binary_cross_entropy_with_logits(o[non_root, _HEAD_FUNC], func_target)

        # find the Y node among the masked nodes of the graphs where it is masked
        y_node = node_s[..., NODE_IS_Y] > 0.5
        y_masked = (y_node & masked).any(1)
        y_logits = out[..., _HEAD_Y].masked_fill(~masked, float("-inf"))[y_masked]
        y_target = y_node[y_masked].float().argmax(-1)
        if y_masked.any():
            loss = loss + F.cross_entropy(y_logits, y_target)
        metrics = {
            "node/root_acc": ((o[:, _HEAD_ROOT] > 0) == (s[:, NODE_IS_ROOT] > 0.5)).float().mean().item(),
            "node/merge_acc": _acc(o[non_root, _HEAD_MERGE], merge_target),
            "node/func_bit_acc": ((o[non_root, _HEAD_FUNC] > 0) == (func_target > 0.5)).float().mean().item()
            if non_root.any()
            else float("nan"),
            "node/y_acc": _acc(y_logits, y_target),
        }
        return loss, metrics

    def _pair_loss(
        self,
        h: torch.Tensor,
        batch: Dict[str, torch.Tensor],
        drop_par: torch.Tensor,
        drop_conf: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        H = h.shape[1]
        ha, hb = h[:, :, None].expand(-1, -1, H, -1), h[:, None, :].expand(-1, H, -1, -1)
        z = self.pair_mlp(torch.cat([ha, hb, ha - hb, ha * hb], dim=-1))  # z[b, a, b']: ordered pair (a, b')

        rel = batch["pair_rel"]
        valid = rel >= 0
        counts = torch.bincount(rel[valid], minlength=len(REL_TYPES)).float()
        weight = counts.sum() / (len(REL_TYPES) * counts.clamp(min=1))  # inverse frequency, rare relations count more
        rel_logits = self.rel_head(z[valid])
        loss = F.cross_entropy(rel_logits, rel[valid], weight=weight) if valid.any() else z.sum() * 0

        reach = batch["pair_dir"] > 0
        dir_target = batch["pair_dir"][reach].clamp(max=N_DIR_BUCKETS) - 1
        dir_logits = self.dir_head(z[reach])
        anc = batch["pair_anc"] > 0
        anc_target = batch["pair_anc"][anc].clamp(max=N_ANC_BUCKETS + 1) - 2
        anc_logits = self.anc_head(z[anc])
        fn_logits = self.fn_head(z[reach])
        if reach.any():
            loss = loss + F.cross_entropy(dir_logits, dir_target)
            loss = loss + F.binary_cross_entropy_with_logits(fn_logits, batch["pair_fn"][reach])
        if anc.any():
            loss = loss + F.cross_entropy(anc_logits, anc_target)

        # dropped edges vs. as many node pairs without any edge, on unordered pairs a < b
        adj = batch["adj"]
        upper = torch.triu(torch.ones(H, H, dtype=torch.bool, device=h.device), diagonal=1) & valid
        dropped = (drop_par | drop_par.transpose(1, 2) | drop_conf) & upper
        no_edge = ~(adj[:, ET_PARENT] | adj[:, ET_PARENT].transpose(1, 2) | adj[:, ET_CONF]) & upper
        p_neg = dropped.sum() / no_edge.sum().clamp(min=1)
        cand = dropped | (no_edge & (torch.rand_like(z[..., 0]) < p_neg))
        # adj is [target, source]: a -> b is adj[b, a], i.e. the transposed entry
        link_target = torch.stack(
            [adj[:, ET_PARENT].transpose(1, 2), adj[:, ET_PARENT], adj[:, ET_CONF]], dim=-1
        ).float()[cand]
        link_logits = self.link_head(z[cand])
        if cand.any():
            loss = loss + F.binary_cross_entropy_with_logits(link_logits, link_target)

        rel_pred = rel_logits.argmax(-1)
        per_class = [(rel_pred[rel[valid] == c] == c).float().mean() for c in range(len(REL_TYPES))]
        per_class = [a.item() for a in per_class if not torch.isnan(a)]
        metrics = {
            "pair/rel_acc": _acc(rel_logits, rel[valid]),
            "pair/rel_balanced_acc": sum(per_class) / max(len(per_class), 1),
            "pair/dir_acc": _acc(dir_logits, dir_target),
            "pair/anc_acc": _acc(anc_logits, anc_target),
            "pair/fn_bit_acc": ((fn_logits > 0) == (batch["pair_fn"][reach] > 0.5)).float().mean().item()
            if reach.any()
            else float("nan"),
            "pair/link_acc": ((link_logits > 0) == (link_target > 0.5)).all(-1).float().mean().item()
            if cand.any()
            else float("nan"),
        }
        return loss, metrics

    # ---- forward

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Corrupts the batch, runs encoder and decoder, and returns the total SSL loss and metrics."""
        masked = self._mask_nodes(batch["node_mask"])
        edge_attr = self._hide_masked_mechanisms(batch["edge_attr"], masked)
        adj_in, drop_par, drop_conf = self._drop_edges(batch["adj"])
        h, e = self.encoder(batch["node_s"], adj_in, edge_attr, masked)

        # re-mask: the decoder must rebuild masked nodes from their visible neighbors only
        hd = torch.where(masked[..., None], self.dmask_token.to(h.dtype), h)
        out = self.node_head(self.decoder(hd, e, adj_in))
        node_loss, node_metrics = self._node_loss(out, batch["node_s"], masked)
        pair_loss, pair_metrics = self._pair_loss(h, batch, drop_par, drop_conf)
        loss = node_loss + pair_loss
        metrics = {"loss": loss.item(), "loss_node": node_loss.item(), "loss_pair": pair_loss.item()}
        return loss, {**metrics, **node_metrics, **pair_metrics}

    @torch.no_grad()
    def embed(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """SCM node representations of the uncorrupted graphs, shape (B, H, d)."""
        h, _ = self.encoder(batch["node_s"], batch["adj"], batch["edge_attr"])
        return h
