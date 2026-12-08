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

With ``identifiable=True`` (ablation X-4 of docs/delevopment/scm_info_exploration.csv) the GNN sees and predicts only
what can in principle be inferred from the observational joint distribution of the columns, see ``identifiable_view``.
With ``inferable=True`` (ablation X-5) it also gets what leaves a clear statistical trace in the columns, such as node
mechanisms and causal direction, with its own input layout, see ``inferable_view``.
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
    N_WIDTH_POWERS,
    NODE_CAT_SHARE,
    NODE_FUNC,
    NODE_IS_ROOT,
    NODE_MERGE,
    NODE_N_COLS,
    NODE_N_OBS_CHILDREN,
    NODE_N_OBS_PARENTS,
    NODE_OBS_CHILD_WIDTHS,
    NODE_OBS_PARENT_WIDTHS,
    NODE_WIDTH,
    CAT_CONV_MODES,
    NODE_IS_Y,
    NUM_CONV_MODES,
    REL_B_ANC,
    REL_INDEP,
    _LOG_MAX_NODES,
    _WIDTH_SCALE,
)

from ._model import DirGINE, NBFLayer, _mlp

# undirected relation of a node pair, merged from the directed REL_TYPES of the encoding
PAIR_REL_TYPES = ["causal_path", "confounded_only", "independent"]
# identifiable mode: causal path vs. confounding is not identifiable, only (in)dependence is
ID_PAIR_REL_TYPES = ["dependent", "independent"]

# hop counts are classified into buckets; longer distances share the last bucket
N_DIST_BUCKETS = 6  # length of the shortest causal path in either direction: 1, 2, ..., 5, >= 6
N_ANC_BUCKETS = 7  # common-ancestor distance 2, 3, ..., 7, >= 8 (each side is at least one hop)

# node head output layout: root (1), [#columns, categorical share] (2), merge (5), function (8)
_HEAD_ROOT = 0
_HEAD_COLS = slice(1, 3)
_HEAD_MERGE = slice(3, 3 + N_MERGE)
_HEAD_FUNC = slice(3 + N_MERGE, 3 + N_MECH)
_NODE_HEAD_DIM = 3 + N_MECH


_N_RESIDUAL = 10  # residual features per orientation of a pair, see ``residual_pair_features``


def _missing_width_match(m: torch.Tensor, p: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Whether a partner's width is among the widths a node misses, shape (B, H, H) ``[b, node, partner]``.

    ``m`` (B, H) is how many neighbors the node misses and ``p`` (B, H, 3) the power sums 1..3 of their widths. For
    ``m <= 3`` these fix the multiset of missing widths: by Newton's identities they give the elementary symmetric
    polynomials, and ``w`` is one of the missing widths iff it is a root of ``prod_i (x - w_i)``. With ``m > 3`` nothing
    is ruled out; with ``m <= 0`` nothing fits.
    """
    e1 = p[..., 0]
    e2 = (p[..., 0] ** 2 - p[..., 1]) / 2
    e3 = (p[..., 0] ** 3 - 3 * p[..., 0] * p[..., 1] + 2 * p[..., 2]) / 6
    e1, e2, e3, m = (t[:, :, None] for t in (e1, e2, e3, m))
    x = w[:, None, :]
    poly = torch.where(m == 1, x - e1, torch.where(m == 2, x**2 - e1 * x + e2, x**3 - e1 * x**2 + e2 * x - e3))
    return (m > 3) | ((m >= 1) & (poly.abs() < 0.5))


@torch.no_grad()
def residual_pair_features(batch: Dict[str, torch.Tensor], adj_in: torch.Tensor) -> torch.Tensor:
    """Which node pairs could be a missing direct edge, from counting alone, shape (B, H, H, 2 * _N_RESIDUAL).

    Every node knows how many direct observed parents / children it has and the power sums of their widths (encoding
    v6); subtracting its visible direct edges in ``adj_in`` gives what it misses. ``s -> t`` can be a missing direct edge
    if ``s`` misses a child of ``t``'s width, ``t`` misses a parent of ``s``'s width, and the pair shows no causal edge;
    it is determined if ``t`` has exactly as many such candidates as it misses (or ``s`` likewise). The features of the
    two orientations are combined by elementwise max / min, so they do not depend on the causal direction. Everything
    is computed from the corrupted input only.
    """
    node_s, mask = batch["node_s"].double(), batch["node_mask"]
    B, H, _ = node_s.shape
    hop = batch["edge_attr"][:, ET_PARENT, ..., N_MECH + 1]
    vis = (adj_in[:, ET_PARENT] & (hop < 1.5)).double()  # [b, t, s]: visible direct edge s -> t
    powers = torch.arange(1, N_WIDTH_POWERS + 1, device=node_s.device, dtype=node_s.dtype)
    w = torch.round(node_s[..., NODE_WIDTH] * _WIDTH_SCALE)
    wp = w[..., None] ** powers

    def _missing(count_col: int, widths_col: slice, vis_partner: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # vis_partner[b, node, partner]: visible direct edge between the node and this partner
        m = torch.round(torch.expm1(node_s[..., count_col] * _LOG_MAX_NODES)) - vis_partner.sum(2)
        p = torch.round(node_s[..., widths_col] * _WIDTH_SCALE**powers) - vis_partner @ wp
        return m, p

    mp, pp = _missing(NODE_N_OBS_PARENTS, NODE_OBS_PARENT_WIDTHS, vis)  # indexed by target
    mc, pc = _missing(NODE_N_OBS_CHILDREN, NODE_OBS_CHILD_WIDTHS, vis.transpose(1, 2))  # indexed by source
    fit_s = _missing_width_match(mc, pc, w)  # [b, s, t]: t fits a child s misses
    fit_t = _missing_width_match(mp, pp, w).transpose(1, 2)  # [b, s, t]: s fits a parent t misses
    eye = torch.eye(H, dtype=torch.bool, device=mask.device)
    valid = mask[:, :, None] & mask[:, None, :] & ~eye
    vis_causal = adj_in[:, ET_PARENT] | adj_in[:, ET_PARENT].transpose(1, 2)
    # [b, s, t]: s -> t can be a missing direct edge
    ok = valid & ~vis_causal & fit_s & fit_t & (mc[:, :, None] > 0) & (mp[:, None, :] > 0)
    n_src, n_tgt = ok.sum(1), ok.sum(2)  # candidate sources per target, candidate targets per source
    det = ok & ((n_src == mp)[:, None, :] | (n_tgt == mc)[:, :, None])
    okf = ok.double()
    m_s = mc.clamp(min=0)[:, :, None].expand(-1, -1, H)
    m_t = mp.clamp(min=0)[:, None, :].expand(-1, H, -1)
    f = torch.stack(
        [
            okf,
            det.double(),
            fit_s.double(),
            fit_t.double(),
            (m_s > 0).double(),
            (m_t > 0).double(),
            torch.log1p(m_s),
            torch.log1p(m_t),
            okf / n_src.clamp(min=1)[:, None, :],
            okf / n_tgt.clamp(min=1)[:, :, None],
        ],
        dim=-1,
    )
    ft = f.transpose(1, 2)  # orientation t -> s
    out = torch.cat([torch.maximum(f, ft), torch.minimum(f, ft)], dim=-1) * valid[..., None]
    return out.float()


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


# ---- identifiable-only view (ablation X-4)


def hop_distance(adj: torch.Tensor) -> torch.Tensor:
    """Shortest hop count from every node to every other node, shape (B, H, H) long (0 if unreachable or equal).

    ``adj[b, s, t]`` (B, H, H) bool is an edge from ``s`` to ``t``; a symmetric ``adj`` is an undirected graph.
    Breadth-first search for all sources at once by boolean matrix products.
    """
    B, H, _ = adj.shape
    a = adj.float()
    reached = torch.eye(H, dtype=torch.bool, device=adj.device).expand(B, H, H).clone()
    frontier = reached.clone()
    dist = torch.zeros(B, H, H, dtype=torch.long, device=adj.device)
    for k in range(1, H):
        frontier = ((frontier.float() @ a) > 0) & ~reached
        if not frontier.any():
            break
        dist[frontier] = k
        reached |= frontier
    return dist


skeleton_distance = hop_distance  # undirected use in the identifiable view


@torch.no_grad()
def identifiable_view(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """The batch with everything a table-only model could never infer removed (rows E-1..E-17 of
    docs/delevopment/scm_info_exploration.csv).

    Kept, all identifiable from the joint distribution of the columns:

    - node vector: only whether the node hosts Y, how many columns it hosts and their categorical share (which columns
      share a node shows as very strong dependence; dtypes are observed). Dropped: root flag, merge / function types,
      DAG degrees, widths (E-5..E-8);
    - edges: only the undirected skeleton of the projected graph, one edge type and no edge features. Dropped: ``->``
      vs ``<->`` and the direction slots (E-10, E-11), latent hop counts and path counts (E-12), path mechanisms
      (E-13), bottleneck usage (E-14);
    - pair targets: dependent vs. independent (E-15) instead of causal path / confounded only / independent, and the
      hop distance in the skeleton instead of the shortest causal path through latent nodes; no common-ancestor
      distance and no path functions. The dropped-edge task only asks whether an edge exists.

    Known gap: unshielded colliders (v-structures) are identifiable too but are not given, so pairs connected only
    through a collider look dependent from the skeleton alone.
    """
    node_s = torch.zeros_like(batch["node_s"])
    keep = [NODE_IS_Y, NODE_N_COLS, NODE_CAT_SHARE]
    node_s[..., keep] = batch["node_s"][..., keep]
    adj = batch["adj"]
    und = adj[:, ET_PARENT] | adj[:, ET_PARENT].transpose(1, 2) | adj[:, ET_CONF]
    # every skeleton edge goes into the symmetric <-> slot, so the encoder cannot tell causal from confounding edges
    adj_id = torch.zeros_like(adj)
    adj_id[:, ET_CONF] = und
    rel = batch["pair_rel"]
    rel_id = torch.where(rel < 0, rel, (rel == REL_INDEP).to(rel.dtype))
    return {
        **batch,
        "node_s": node_s,
        "adj": adj_id,
        "edge_attr": torch.zeros_like(batch["edge_attr"]),
        "pair_rel": rel_id,
        "pair_dir": skeleton_distance(und),
        "pair_anc": torch.zeros_like(batch["pair_anc"]),
        "pair_fn": torch.zeros_like(batch["pair_fn"]),
    }


def identifiable_col_x(col_x: torch.Tensor) -> torch.Tensor:
    """Column vectors (..., 12) reduced to their identifiable part (E-3, E-4).

    Keeps whether the column is Y and its number of categories (which also tells numerical from categorical). The
    converter modes of feature columns are dropped: their sub-modes only change what a node passes to its children.
    For Y only whether it is a neighbor (hard boundary) or softmax (noisy) converter is kept, since that is its label
    noise level, written into the ``neighbor_id`` / ``softmax_id`` slot.
    """
    out = torch.zeros_like(col_x)
    out[..., :2] = col_x[..., :2]
    cat0 = 2 + len(NUM_CONV_MODES)
    neighbor = [cat0 + i for i, m in enumerate(CAT_CONV_MODES) if m.startswith("neighbor")]
    softmax = [cat0 + i for i, m in enumerate(CAT_CONV_MODES) if m.startswith("softmax")]
    is_y = col_x[..., 0] > 0.5
    out[..., cat0 + CAT_CONV_MODES.index("neighbor_id")] = (is_y & (col_x[..., neighbor].sum(-1) > 0)).to(out.dtype)
    out[..., cat0 + CAT_CONV_MODES.index("softmax_id")] = (is_y & (col_x[..., softmax].sum(-1) > 0)).to(out.dtype)
    return out


# ---- inferable view (ablation X-5): identifiable plus statistically inferable information

# SCM node vector of the inferable view (18): [hosts Y, #columns, categorical share, merge (5), function (8),
# log(1 + ->-in-degree) / log(32), log(1 + ->-out-degree) / log(32)], degrees in the projected graph
INF_NODE_DIM = 3 + N_MECH + 2
INF_MERGE = slice(3, 3 + N_MERGE)
INF_FUNC = slice(3 + N_MERGE, 3 + N_MECH)
INF_N_IN, INF_N_OUT = 3 + N_MECH, 4 + N_MECH
# per-type edge input: only that the edge exists (type and direction come from the channel)
INF_EDGE_DIM = 1
# column vector of the inferable view (9): [is Y, log(cat_size) / log(200), categorical converter mode (7)]
INF_COL_DIM = 2 + len(CAT_CONV_MODES)


@torch.no_grad()
def inferable_view(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """The batch reduced to information that is identifiable or leaves a clear statistical trace in the columns
    (tiers A + B of the identifiability column of docs/delevopment/scm_info_exploration.csv).

    The stage-1 prior adds no noise, so a non-root node is a deterministic function of its parents: function shapes
    and the asymmetry of many-to-one functions are visible in the data. Kept, with its own input layout (no zero
    padding of the full encoding):

    - node vector (``INF_NODE_DIM``): hosts Y, #columns, categorical share, the node's merge and function types, and
      its in- / out-degree over ``->`` edges of the projected graph. Merge / function are zeroed for nodes without an
      incoming ``->`` edge: a node whose only parents are pure latent cannot be told from a root (its mechanism acts
      on unobserved inputs), so keeping them would leak the true root flag;
    - edges: the typed projected graph (``->``, ``<-``, ``<->``, so direction and causal vs. confounding), each edge
      only with the feature "exists". Mechanisms along latent paths, bottleneck usage, latent hop and path counts are
      dropped; the mechanism of a direct edge is already the child's node mechanism;
    - pair targets: causal path / confounded only / independent, and the length of the shortest ``->`` path between
      the two observed nodes in the projected graph (latent hops not counted). No common-ancestor distance, no path
      functions.

    Dropped: widths and their power sums, full-DAG degrees and the true root flag, everything about pure latent
    nodes, and ``link_residual``.
    """
    adj = batch["adj"]
    par = adj[:, ET_PARENT]  # [b, target, source]: source -> target
    n_in, n_out = par.sum(-1), par.sum(-2)
    s = batch["node_s"]
    node_s = s.new_zeros(*s.shape[:2], INF_NODE_DIM)
    node_s[..., :3] = s[..., [NODE_IS_Y, NODE_N_COLS, NODE_CAT_SHARE]]
    has_par = (n_in > 0).to(s.dtype)[..., None]
    node_s[..., INF_MERGE] = s[..., NODE_MERGE] * has_par
    node_s[..., INF_FUNC] = s[..., NODE_FUNC] * has_par
    node_s[..., INF_N_IN] = torch.log1p(n_in.to(s.dtype)) / _LOG_MAX_NODES
    node_s[..., INF_N_OUT] = torch.log1p(n_out.to(s.dtype)) / _LOG_MAX_NODES
    rel, _, _ = symmetric_pair_targets(batch)
    d = hop_distance(par.transpose(1, 2))  # [b, a, b']: shortest -> path from a to b'
    return {
        **batch,
        "node_s": node_s,
        "edge_attr": adj[..., None].to(batch["edge_attr"].dtype),
        "pair_rel": rel,
        "pair_dir": torch.maximum(d, d.transpose(1, 2)),
        "pair_anc": torch.zeros_like(batch["pair_anc"]),
        "pair_fn": torch.zeros_like(batch["pair_fn"]),
    }


def inferable_col_x(col_x: torch.Tensor) -> torch.Tensor:
    """Column vectors (..., 12) reduced to the inferable view (..., ``INF_COL_DIM``).

    Keeps whether the column is Y, its number of categories and the categorical converter mode: neighbor (hard
    boundary) vs. softmax (sampled) is the noise level of the column, and the sub-mode decides whether children see
    the category or the continuous values behind it. The numerical mode (id vs. Kumaraswamy warping of what children
    see) is dropped, it cannot be told from the nonlinearity of the children's functions.
    """
    cat0 = 2 + len(NUM_CONV_MODES)
    return torch.cat([col_x[..., :2], col_x[..., cat0:]], dim=-1)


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

    link_residual : bool, default=False
        Add an embedding of ``residual_pair_features`` (which pairs could be a missing direct edge by the counts and
        widths each node misses) to the pair representation of the dropped-edge head. The counting is exact arithmetic
        on the input that message passing over log-scaled counts does not learn reliably.

    identifiable : bool, default=False
        Train and embed on ``identifiable_view`` of every batch: only information a table-only model could infer
        enters the encoder and the targets (ablation X-4). Incompatible with ``link_residual``, whose counts and
        widths are not identifiable. Kept for the run trained with it (gnn_r9_id_ep2); it reuses the full input
        layout with the dropped fields zeroed.

    inferable : bool, default=False
        Train and embed on ``inferable_view`` of every batch: identifiable plus statistically inferable information
        (ablation X-5), with its own smaller node / edge input layout. Exclusive with ``identifiable`` and
        ``link_residual``.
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
        link_residual: bool = False,
        identifiable: bool = False,
        inferable: bool = False,
    ):
        super().__init__()
        if (identifiable or inferable) and link_residual:
            raise ValueError("link_residual reads node counts and widths, which the reduced views remove")
        if identifiable and inferable:
            raise ValueError("identifiable and inferable are exclusive views")
        self.identifiable = identifiable
        self.inferable = inferable
        self.p_edge = p_edge
        self.clean_view = clean_view
        self.loss_weights = loss_weights
        self.hard_negatives = hard_negatives
        self.p_edge_jitter = p_edge_jitter
        dims = dict(node_dim=INF_NODE_DIM, edge_dim=INF_EDGE_DIM) if inferable else {}
        self.encoder = DirGINE(d, n_layers, edge_mode=edge_mode, **dims)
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
        self.rel_head = nn.Linear(d, len(ID_PAIR_REL_TYPES if identifiable else PAIR_REL_TYPES))
        self.dist_head = nn.Linear(d, N_DIST_BUCKETS)
        self.anc_head = nn.Linear(d, N_ANC_BUCKETS)
        self.fn_head = nn.Linear(d, N_MECH)
        # causal edge (either direction), confounding edge
        self.link_head = _mlp(d, 2, 2 * d) if link_mlp else nn.Linear(d, 2)
        # input: pair representation, current logits, and per channel the sum and product of the edge mass the two
        # ends get from all other pairs (symmetric in the two ends)
        self.link_refine = nn.ModuleList(_mlp(d + 6, 2, d) for _ in range(link_refine))
        if transe_layers > 0:
            self.transe_encoder = DirGINE(d, transe_layers, edge_mode=edge_mode, **dims)
            self.transe_rel = nn.Parameter(torch.randn(2, d) * 0.1)  # causal edge, confounding edge
            self.transe_gamma = nn.Parameter(torch.zeros(2))
            self.transe_scale = nn.Parameter(torch.ones(2))
        else:
            self.transe_encoder = None
        self.link_residual = _mlp(2 * _N_RESIDUAL, d, d) if link_residual else None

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
        cols_loss = _mean_or_zero((o[:, _HEAD_COLS] - s[:, [NODE_N_COLS, NODE_CAT_SHARE]]).pow(2))
        if self.identifiable:
            # root / merge / function are not identifiable (E-5, E-6); only the column counts are left
            return cols_loss, {"node/cols_mse": cols_loss.item()}
        if self.inferable:
            # inferable layout: no root flag; merge / function only where they are given (nodes with a -> parent)
            has_mech = s[:, INF_MERGE].sum(-1) > 0
            merge_target = s[has_mech, INF_MERGE].argmax(-1)
            func_target = (s[has_mech, INF_FUNC] > 0).float()
            loss = cols_loss
            if has_mech.any():
                loss = loss + F.cross_entropy(o[has_mech, _HEAD_MERGE], merge_target)
                loss = loss + F.binary_cross_entropy_with_logits(o[has_mech, _HEAD_FUNC], func_target)
            metrics = {
                "node/cols_mse": cols_loss.item(),
                "node/merge_acc": _acc(o[has_mech, _HEAD_MERGE], merge_target),
                "node/func_bit_acc": ((o[has_mech, _HEAD_FUNC] > 0) == (func_target > 0.5)).float().mean().item()
                if has_mech.any()
                else float("nan"),
            }
            return loss, metrics
        loss = F.binary_cross_entropy_with_logits(o[:, _HEAD_ROOT], s[:, NODE_IS_ROOT])
        loss = loss + cols_loss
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
        """Relation, path distance, common-ancestor distance and path functions, all defined on the full graph.

        In identifiable mode (``batch`` already passed through ``identifiable_view``): dependent / independent and the
        skeleton hop distance only; the common-ancestor and path-function targets are empty there and skipped. In
        inferable mode (``inferable_view``): causal path / confounded only / independent and the ``->`` hop distance
        between observed nodes, also without common-ancestor and path-function targets.
        """
        if self.identifiable or self.inferable:
            rel, dist, fn = batch["pair_rel"], batch["pair_dir"], None
        else:
            rel, dist, fn = symmetric_pair_targets(batch)
        n_rel = self.rel_head.out_features
        valid = self._valid_pairs(batch)
        upper = torch.triu(torch.ones_like(valid[0]), diagonal=1)

        counts = torch.bincount(rel[valid], minlength=n_rel).float()
        weight = counts.sum() / (n_rel * counts.clamp(min=1))  # inverse frequency
        rel_logits = self.rel_head(z[valid])
        loss = F.cross_entropy(rel_logits, rel[valid], weight=weight) if valid.any() else z.sum() * 0

        path = (dist > 0) & upper
        dist_target = dist[path].clamp(max=N_DIST_BUCKETS) - 1
        dist_logits = self.dist_head(z[path])
        if path.any():
            loss = loss + F.cross_entropy(dist_logits, dist_target)
        nan = float("nan")
        metrics = {"pair/dist_acc": _acc(dist_logits, dist_target)}
        if fn is not None:
            fn_logits = self.fn_head(z[path])
            fn_target = fn[path]
            anc = (batch["pair_anc"] > 0) & upper
            anc_target = batch["pair_anc"][anc].clamp(max=N_ANC_BUCKETS + 1) - 2
            anc_logits = self.anc_head(z[anc])
            if path.any():
                loss = loss + F.binary_cross_entropy_with_logits(fn_logits, fn_target)
            if anc.any():
                loss = loss + F.cross_entropy(anc_logits, anc_target)
            fn_correct = (fn_logits > 0) == (fn_target > 0.5)
            metrics |= {
                "pair/anc_acc": _acc(anc_logits, anc_target),
                "pair/fn_bit_acc": fn_correct.float().mean().item() if path.any() else nan,
                "pair/fn_exact": fn_correct.all(-1).float().mean().item() if path.any() else nan,
            }

        rel_pred = rel_logits.argmax(-1)
        per_class = [(rel_pred[rel[valid] == c] == c).float().mean() for c in range(n_rel)]
        per_class = [a.item() for a in per_class if not torch.isnan(a)]
        metrics |= {
            "pair/rel_acc": _acc(rel_logits, rel[valid]),
            "pair/rel_balanced_acc": sum(per_class) / max(len(per_class), 1),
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
        if batch["edge_attr"].shape[-1] > N_MECH + 1:
            direct = adj[:, ET_PARENT] & (batch["edge_attr"][:, ET_PARENT, ..., N_MECH + 1] < 1.5)
        else:  # inferable view: hop counts are not part of the input, the direct / mediated split is not reported
            direct = torch.zeros_like(adj[:, ET_PARENT])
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
        batch = self._view(batch)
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
        z_link = z_drop
        if self.link_residual is not None:
            z_link = z_drop + self.link_residual(residual_pair_features(batch, adj_in).to(z_drop.dtype))
        link_loss, link_metrics = self._link_loss(z_link, batch, drop_par, drop_conf, adj_in, transe)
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
        batch = self._view(batch)
        h, e, adj = self.encoder(batch["node_s"], batch["adj"], batch["edge_attr"], return_edges=True)
        return self.pair_repr(h, e, adj, batch["node_mask"])

    @torch.no_grad()
    def embed(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """SCM node representations of the uncorrupted graphs, shape (B, H, d)."""
        batch = self._view(batch)
        return self.encoder(batch["node_s"], batch["adj"], batch["edge_attr"])

    def _view(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self.identifiable:
            return identifiable_view(batch)
        if self.inferable:
            return inferable_view(batch)
        return batch
