"""
Offline encoding of graph records (see ``_record.py``) into the two-level representation of
docs/delevopment/Encoding.md.

- **SCM level**: one node per *observed* DAG node (a node that hosts at least one kept column or the target Y);
  nodes that host no kept column are *pure latent* and only enter through the edges. Three edge types:

  - ``->`` (0): observed node a reaches observed node b through a directed path whose intermediate nodes are all
    pure latent;
  - ``<-`` (1): reverse copy of every ``->`` edge (built by the GNN, not stored);
  - ``<->`` (2): a pure latent node c reaches both a and b through pure latent paths.

- **Column level**: every column TabICL sees (kept features in final order, then Y) gets a 12-dim vector describing
  how it is read from its SCM node, plus the index of that node. Columns on the same node share the node's
  representation, so there are no column-to-column edges.

Besides the GNN inputs, the encoding stores the self-supervised targets of GNN.md that are not part of the input:
pairwise relations between observed nodes computed on the *full* DAG (paths may go through observed nodes).

Feature layout:

- SCM node vector (19): ``[hosts Y, log(1 + #columns) / log(101), share of categorical columns, is root,
  mean of the 13 merge/function dims of the incoming step edges, log(1 + #parents) and log(1 + #children) in the
  full DAG / log(32)]``;
- step edge vector of a DAG edge a -> b (14): ``[merge one-hot (5), function multi-hot (8), usage]``;
- projected edge vector (16): ``[13 step dims summed along a path and averaged over paths, bottleneck usage,
  shortest hop count, log(1 + number of paths / common latent ancestors)]``;
- column vector (12): ``[is Y, log(cat_size) / log(200), one-hot converter mode (3 numerical + 7 categorical)]``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

# Bump whenever the meaning or layout of an encoded field changes; encodings of different versions must not be mixed.
# v1: column-level projected graph with == edges. v2: two-level (SCM nodes + columns) with SSL pair targets.
# v3: the 13 merge/function dims of projected edges are summed along each path (how often each type occurs) instead
#     of averaged, then averaged over paths; a mean along the path dilutes the types of long paths.
# v4: SCM node vector gains the number of parents and children in the full DAG (node attributes like "is root"),
#     so a node can tell how many inputs its function takes even when an edge is missing.
# v5: also how many of those parents / children are observed nodes. On the full graph these equal the number of
#     direct (1-hop) projected edges, so they add no information there; they let the dropped-edge task tell a missing
#     direct edge from a latent parent that expands into several projected edges.
# v6: node width (dimension of the node's matrix in the SCM) and the widths of its observed parents / children as
#     power sums (sum of w, w^2, w^3). A child's input slices fix its parents' widths, so these are node attributes
#     too; subtracting the visible neighbours' widths tells which width a missing neighbour has.
ENCODING_VERSION = 6

NUM_CONV_MODES = ["id", "kumar", "act"]
CAT_CONV_MODES = [
    "neighbor_id",
    "neighbor_disc",
    "neighbor_func",
    "neighbor_int",
    "softmax_id",
    "softmax_disc",
    "softmax_int",
]
MERGE_TYPES = ["concat", "sum", "product", "max", "logsumexp"]
FUNCTION_TYPES = ["mlp", "tree", "disc", "lin", "quad", "gp", "em", "prod"]

N_MERGE, N_FUNC = len(MERGE_TYPES), len(FUNCTION_TYPES)
N_MECH = N_MERGE + N_FUNC  # 13 merge + function dims
STEP_DIM = N_MECH + 1  # 14
EDGE_DIM = N_MECH + 3  # 16
N_WIDTH_POWERS = 3
NODE_DIM = 4 + N_MECH + 5 + 2 * N_WIDTH_POWERS  # 28
COL_DIM = 2 + len(NUM_CONV_MODES) + len(CAT_CONV_MODES)  # 12

# slices of the SCM node vector, also used as reconstruction targets
NODE_IS_Y, NODE_N_COLS, NODE_CAT_SHARE, NODE_IS_ROOT = 0, 1, 2, 3
NODE_MERGE = slice(4, 4 + N_MERGE)
NODE_FUNC = slice(4 + N_MERGE, 4 + N_MECH)
NODE_N_PARENTS, NODE_N_CHILDREN = 4 + N_MECH, 5 + N_MECH
NODE_N_OBS_PARENTS, NODE_N_OBS_CHILDREN = 6 + N_MECH, 7 + N_MECH
NODE_WIDTH = 8 + N_MECH
NODE_OBS_PARENT_WIDTHS = slice(9 + N_MECH, 9 + N_MECH + N_WIDTH_POWERS)
NODE_OBS_CHILD_WIDTHS = slice(9 + N_MECH + N_WIDTH_POWERS, 9 + N_MECH + 2 * N_WIDTH_POWERS)

EDGE_TYPES = ["->", "<-", "<->"]
ET_PARENT, ET_CHILD, ET_CONF = range(3)

# causal relation of an ordered pair (a, b) of observed nodes in the full DAG
REL_TYPES = ["a_ancestor_of_b", "b_ancestor_of_a", "confounded_only", "independent"]
REL_A_ANC, REL_B_ANC, REL_CONF, REL_INDEP = range(4)

# categorical columns have at most 200 values and a table at most 100 features + Y, so both logs lie in [0, 1]
_LOG_MAX_CAT = np.log(200.0)
_LOG_MAX_COLS = np.log(101.0)
_LOG_MAX_NODES = np.log(32.0)  # a graph has at most 32 nodes
_WIDTH_SCALE = 32.0


# ---- column vectors


def _column_vector(feature: Dict[str, Any], converter: Dict[str, Any]) -> np.ndarray:
    x = np.zeros(COL_DIM, dtype=np.float32)
    x[0] = float(feature["group"] == "y")
    if feature["cat_size"] > 1:
        x[1] = np.log(feature["cat_size"]) / _LOG_MAX_CAT
    if converter["kind"] == "num":
        x[2 + NUM_CONV_MODES.index(converter["mode"])] = 1.0
    else:
        x[2 + len(NUM_CONV_MODES) + CAT_CONV_MODES.index(converter["mode"])] = 1.0
    return x


# ---- step edge vectors of the original DAG


def _function_types(fn: Dict[str, Any], out: np.ndarray) -> None:
    """Sets the multi-hot bits of a function and, for prod, of its nested children."""
    out[FUNCTION_TYPES.index(fn["type"])] = 1.0
    for child in fn.get("children", []):
        _function_types(child, out)


def _concat_usage(fn: Dict[str, Any], start: int, end: int) -> float:
    """Share of a Concat function's input that comes from the parent occupying ``[start, end)``.

    tree: share of the splits made on the parent's dimensions; quad: share of the selected inputs (0 = dead edge);
    other types use every input dimension, so the share is the parent's share of the input width. A prod function
    uses an input if any of its two children does, so it takes the larger of its children's shares.
    """
    if fn["type"] == "prod":
        return max(_concat_usage(c, start, end) for c in fn["children"])
    if fn["type"] in ("tree", "quad"):
        usage = fn["input_usage"]
        total = float(usage.sum())
        return float(usage[start:end].sum()) / total if total > 0 else 0.0
    return (end - start) / fn["in_features"]


def _step_vectors(node: Dict[str, Any]) -> np.ndarray:
    """14-dim step vector of every incoming edge of a fitted non-root node, shape (n_parents, 14)."""
    merge = node["merge"]
    t = np.zeros((len(node["parents"]), STEP_DIM), dtype=np.float32)
    if merge["type"] == "concat":
        fn = merge["functions"][0]
        t[:, 0] = 1.0
        fn_bits = np.zeros(N_FUNC, dtype=np.float32)
        _function_types(fn, fn_bits)
        t[:, N_MERGE:N_MECH] = fn_bits
        for k, (start, end) in enumerate(merge["parent_slices"]):
            t[k, -1] = _concat_usage(fn, start, end)
    else:
        # Agg: one function per parent, each sees the whole parent matrix, so the parent is always fully used
        t[:, MERGE_TYPES.index(merge["op"])] = 1.0
        for k, fn in enumerate(merge["functions"]):
            _function_types(fn, t[k, N_MERGE:N_MECH])
        t[:, -1] = 1.0
    return t


# ---- pure latent path statistics (GNN input edges)


def _latent_paths(
    start: int,
    children: List[np.ndarray],
    step: np.ndarray,
    observed: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Statistics of all directed paths from ``start`` whose intermediate nodes are pure latent.

    Paths stop at the first observed node they reach. Nodes are in topological order (parents have smaller
    indices), so one forward sweep is exact. Path counts and summed step vectors are propagated together, so the
    13 step dims can be summed per path and averaged over paths without enumerating them (their number can be
    exponential).

    Returns
    -------
    n_paths : (n,) float64
        Number of such paths ending at each node.
    path_sum : (n, 13) float64
        Sum over these paths of the step vectors summed along each path.
    widest : (n,) float64
        Max over paths of the min step usage along the path (bottleneck usage), -1 if unreachable.
    shortest : (n,) float64
        Smallest hop count, inf if unreachable.
    """
    n = len(children)
    cnt = np.zeros((n, n + 1))  # cnt[v, L]: number of paths of length L ending at v
    vec = np.zeros((n, n + 1, N_MECH))  # vec[v, L]: sum over those paths of the sum of their step vectors
    widest = np.full(n, -1.0)
    shortest = np.full(n, np.inf)
    cnt[start, 0] = 1.0
    widest[start] = np.inf
    shortest[start] = 0.0
    for v in range(start, n):
        if cnt[v].sum() == 0 or (v != start and observed[v]):
            continue
        ws = children[v]
        if len(ws) == 0:
            continue
        t = step[v, ws]  # (k, 14)
        cnt[ws, 1:] += cnt[v, :-1]
        vec[ws, 1:] += vec[v, :-1][None] + cnt[v, :-1][None, :, None] * t[:, None, :N_MECH]
        widest[ws] = np.maximum(widest[ws], np.minimum(widest[v], t[:, -1]))
        shortest[ws] = np.minimum(shortest[ws], shortest[v] + 1)
    n_paths = cnt[:, 1:].sum(axis=1)
    path_sum = vec[:, 1:].sum(axis=1)
    n_paths[start], path_sum[start] = 0.0, 0.0
    widest[start], shortest[start] = -1.0, np.inf
    return n_paths, path_sum, widest, shortest


def _projected_edges(
    children: List[np.ndarray],
    step: np.ndarray,
    observed: np.ndarray,
    fitted: np.ndarray,
    host_of_node: np.ndarray,
    confounder_agg: str,
) -> Tuple[List[Tuple[int, int]], List[int], List[np.ndarray]]:
    edges, types, attrs = [], [], []

    # -> edges: pure latent paths between observed nodes
    for s in np.flatnonzero(observed):
        n_paths, path_sum, widest, shortest = _latent_paths(s, children, step, observed)
        for t in np.flatnonzero(observed & (n_paths > 0)):
            attr = np.concatenate([path_sum[t] / n_paths[t], [widest[t], shortest[t], np.log1p(n_paths[t])]])
            edges.append((host_of_node[s], host_of_node[t]))
            types.append(ET_PARENT)
            attrs.append(attr)

    # <-> edges: every pure latent node c contributes to all pairs of observed nodes it reaches
    conf: Dict[Tuple[int, int], List[np.ndarray]] = {}
    for c in np.flatnonzero(~observed & fitted):
        n_paths, path_sum, widest, shortest = _latent_paths(c, children, step, observed)
        reached = np.flatnonzero(observed & (n_paths > 0))
        for k, a in enumerate(reached):
            for b in reached[k + 1 :]:
                # a confounding path is c ~> a plus c ~> b, so the per-path sums of the two segments add up; the
                # channel is as strong as its weaker segment
                mech = path_sum[a] / n_paths[a] + path_sum[b] / n_paths[b]
                stats = np.concatenate([mech, [min(widest[a], widest[b]), shortest[a] + shortest[b]]])
                conf.setdefault((host_of_node[a], host_of_node[b]), []).append(stats)
    for (ha, hb), per_c in conf.items():
        per_c = np.stack(per_c)
        usage = per_c[:, -2].max() if confounder_agg == "max" else per_c[:, -2].mean()
        attr = np.concatenate([per_c[:, :-2].mean(axis=0), [usage, per_c[:, -1].min(), np.log1p(len(per_c))]])
        edges.append((ha, hb))
        types.append(ET_CONF)
        attrs.append(attr)
    return edges, types, attrs


# ---- self-supervised pair targets on the full DAG


def _pair_targets(children: List[np.ndarray], step: np.ndarray, host_node: np.ndarray) -> Dict[str, np.ndarray]:
    """Pairwise targets between observed nodes, computed on the full DAG (paths may pass observed nodes).

    Returns ``pair_rel`` (H, H) relation type (``REL_TYPES``, -1 on the diagonal), ``pair_dir`` (H, H) shortest
    directed hop count from a to b (0 if b is not reachable from a), ``pair_anc`` (H, H) smallest
    ``dist(c, a) + dist(c, b)`` over common ancestors c distinct from a and b (0 if there is none) and ``pair_fn``
    (H, H, 13) merge/function types seen on any directed path from a to b.
    """
    n = len(children)
    bits = step[:, :, :N_MECH] > 0
    dist = np.full((n, n), np.inf)  # dist[s, t]: shortest directed hop count, inf if unreachable or s == t
    fn = np.zeros((n, n, N_MECH), dtype=bool)
    for s in range(n):
        d = np.full(n, np.inf)
        d[s] = 0.0
        for v in range(s, n):
            ws = children[v]
            if not np.isfinite(d[v]) or len(ws) == 0:
                continue
            d[ws] = np.minimum(d[ws], d[v] + 1)
            fn[s, ws] |= fn[s, v] | bits[v, ws]
        d[s] = np.inf
        dist[s] = d

    dh = dist[np.ix_(host_node, host_node)]
    # common ancestors: dist[c, a] is inf for c == a, so a and b themselves are excluded automatically
    to_hosts = dist[:, host_node]
    anc = (to_hosts[:, :, None] + to_hosts[:, None, :]).min(axis=0)

    rel = np.full(dh.shape, REL_INDEP, dtype=np.int8)
    rel[np.isfinite(anc)] = REL_CONF
    rel[np.isfinite(dh.T)] = REL_B_ANC
    rel[np.isfinite(dh)] = REL_A_ANC
    np.fill_diagonal(rel, -1)
    return {
        "pair_rel": rel,
        "pair_dir": np.where(np.isfinite(dh), dh, 0).astype(np.int8),
        "pair_anc": np.where(np.isfinite(anc), anc, 0).astype(np.int8),
        "pair_fn": fn[np.ix_(host_node, host_node)],
    }


# ---- record -> two-level encoding


def encode_graph_record(record: Dict[str, Any], confounder_agg: str = "max") -> Dict[str, np.ndarray]:
    """Encodes one graph record into the two-level representation plus self-supervised targets.

    Parameters
    ----------
    record : dict
        Graph record of one dataset as saved by ``python -m tabicl.prior --save_graphs True``.

    confounder_agg : {"max", "mean"}, default="max"
        How the confounding strengths of several common latent ancestors are combined into the usage of a ``<->``
        edge: the strongest channel (max) or the overall confounding (mean).

    Returns
    -------
    dict
        SCM level (H observed nodes, ordered by DAG index):

        - ``node_s`` (H, 17): SCM node vectors;
        - ``host_node`` (H,): DAG node index of every observed node;
        - ``edge_index`` (2, E), ``edge_type`` (E,), ``edge_attr`` (E, 16): ``->`` edges (cause, effect) and
          ``<->`` edges (stored once, smaller index first); ``<-`` edges are the reverse of ``->`` edges;
        - ``pair_rel``, ``pair_dir``, ``pair_anc``, ``pair_fn``: self-supervised pair targets, see
          ``_pair_targets``.

        Column level (d kept columns in final order, then Y):

        - ``col_x`` (d + 1, 12): column vectors;
        - ``col_host`` (d + 1,): index (into ``host_node``) of the SCM node every column is read from.

        Plus ``version`` and ``num_classes``.
    """
    if confounder_agg not in ("max", "mean"):
        raise ValueError(f"Unknown confounder_agg {confounder_agg!r}")
    nodes = record["nodes"]
    n = record["n_nodes"]
    d = record["dataset"]["d"]

    # columns in TabICL order: kept features by final_idx, then Y
    columns: List[Tuple[str, Dict[str, Any]] | None] = [None] * (d + 1)
    for name, f in record["features"].items():
        if f["group"] == "y":
            columns[d] = (name, f)
        elif f["kept"]:
            columns[f["final_idx"]] = (name, f)
    assert all(c is not None for c in columns), "record does not cover every column"

    converters = {c["feature"]: c for node in nodes if node["fitted"] for c in node["converters"]}
    col_x = np.stack([_column_vector(f, converters[name]) for name, f in columns])
    col_dag_node = np.array([f["node"] for _, f in columns])

    observed = np.zeros(n, dtype=bool)
    observed[col_dag_node] = True
    host_node = np.flatnonzero(observed)
    host_of_node = np.full(n, -1)
    host_of_node[host_node] = np.arange(len(host_node))
    col_host = host_of_node[col_dag_node]

    # dense step vectors of the original DAG; unfitted (pruned) nodes have no observed descendant and are skipped
    step = np.zeros((n, n, STEP_DIM), dtype=np.float32)
    in_mean = np.zeros((n, N_MECH), dtype=np.float32)
    children: List[List[int]] = [[] for _ in range(n)]
    for b, node in enumerate(nodes):
        if not node["fitted"] or not node["parents"]:
            continue
        t = _step_vectors(node)
        step[node["parents"], b] = t
        in_mean[b] = t[:, :N_MECH].mean(axis=0)
        for p in node["parents"]:
            children[p].append(b)
    children_arr = [np.array(c, dtype=np.int64) for c in children]
    fitted = np.array([node["fitted"] for node in nodes])

    # SCM node vectors: what the node hosts and how it is generated
    n_cols = np.bincount(col_host, minlength=len(host_node))
    n_cat = np.bincount(col_host, weights=col_x[:, 1] > 0, minlength=len(host_node))
    node_s = np.zeros((len(host_node), NODE_DIM), dtype=np.float32)
    node_s[col_host[d], NODE_IS_Y] = 1.0
    node_s[:, NODE_N_COLS] = np.log1p(n_cols) / _LOG_MAX_COLS
    node_s[:, NODE_CAT_SHARE] = n_cat / n_cols
    node_s[:, NODE_IS_ROOT] = [not nodes[a]["parents"] for a in host_node]
    node_s[:, 4 : 4 + N_MECH] = in_mean[host_node]
    # degrees in the full DAG (pruned children never computed are not counted)
    node_s[:, NODE_N_PARENTS] = [np.log1p(len(nodes[a]["parents"])) / _LOG_MAX_NODES for a in host_node]
    node_s[:, NODE_N_CHILDREN] = [np.log1p(len(children_arr[a])) / _LOG_MAX_NODES for a in host_node]
    node_s[:, NODE_N_OBS_PARENTS] = [np.log1p(observed[nodes[a]["parents"]].sum()) / _LOG_MAX_NODES for a in host_node]
    node_s[:, NODE_N_OBS_CHILDREN] = [np.log1p(observed[children_arr[a]].sum()) / _LOG_MAX_NODES for a in host_node]
    width = np.array([node.get("width", 0) for node in nodes], dtype=np.float64) / _WIDTH_SCALE
    powers = np.arange(1, N_WIDTH_POWERS + 1)

    def _width_sums(idx: np.ndarray) -> np.ndarray:
        w = width[idx[observed[idx]]]
        return (w[:, None] ** powers).sum(axis=0)

    node_s[:, NODE_WIDTH] = width[host_node]
    node_s[:, NODE_OBS_PARENT_WIDTHS] = [_width_sums(np.array(nodes[a]["parents"], dtype=np.int64)) for a in host_node]
    node_s[:, NODE_OBS_CHILD_WIDTHS] = [_width_sums(children_arr[a]) for a in host_node]

    edges, types, attrs = _projected_edges(children_arr, step, observed, fitted, host_of_node, confounder_agg)

    return {
        "version": ENCODING_VERSION,
        "num_classes": int(record["dataset"]["num_classes"]),
        "node_s": node_s,
        "host_node": host_node.astype(np.int16),
        "edge_index": np.array(edges, dtype=np.int16).reshape(-1, 2).T,
        "edge_type": np.array(types, dtype=np.int8),
        "edge_attr": np.array(attrs, dtype=np.float32).reshape(-1, EDGE_DIM),
        **_pair_targets(children_arr, step, host_node),
        "col_x": col_x,
        "col_host": col_host.astype(np.int16),
    }
