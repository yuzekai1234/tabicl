"""
Offline encoding of graph records (see ``_record.py``) into the projected graph of docs/delevopment/Encoding.md.

The projected graph has one node per column TabICL sees (the kept features in their final order, then the target
Y as the last node) and four edge types between columns i, j with host DAG nodes h(i), h(j):

- ``->`` (0): h(i) reaches h(j) through a directed path whose intermediate nodes are all pure latent;
- ``<-`` (1): reverse copy of every ``->`` edge (source = effect, target = cause);
- ``<->`` (2): a pure latent node c reaches both h(i) and h(j) through pure latent paths;
- ``==`` (3): h(i) == h(j), both columns are extracted from the same DAG node.

A DAG node is *observed* if it hosts at least one kept column or Y, and *pure latent* otherwise (this includes nodes
whose columns were all deleted as constant).

All columns on the same host share the same relations, so ``encode_graph_record`` stores the graph at host level
(compact: a few KB per dataset) and ``to_column_graph`` expands it to columns when the GNN needs it.

Feature layout (Encoding.md):

- node vector (12): ``[is_y, log(cat_size)/log(200), one-hot of the converter mode (3 numerical + 7 categorical)]``;
- step edge vector of a DAG edge a -> b (14): ``[merge one-hot (5), function multi-hot (8), usage]``;
- projected edge vector (16): ``[mean of the 13 step dims over paths, bottleneck usage, shortest hop count,
  log(1 + number of paths / common latent ancestors)]``;
- the 32-dim direction-aware edge input is produced by ``expand_edge_direction``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

# Bump whenever the meaning or layout of an encoded field changes; encodings of different versions must not be mixed.
ENCODING_VERSION = 1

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

NODE_DIM = 2 + len(NUM_CONV_MODES) + len(CAT_CONV_MODES)  # 12
STEP_DIM = len(MERGE_TYPES) + len(FUNCTION_TYPES) + 1  # 14
EDGE_DIM = STEP_DIM - 1 + 3  # 16

EDGE_TYPES = ["->", "<-", "<->", "=="]
ET_PARENT, ET_CHILD, ET_CONF, ET_SAME = range(4)

# categorical columns have at most 200 values in the TabICL prior, so log(cat_size) / log(200) lies in [0, 1]
_LOG_MAX_CAT = np.log(200.0)


# ---- node vectors


def _node_vector(feature: Dict[str, Any], converter: Dict[str, Any]) -> np.ndarray:
    x = np.zeros(NODE_DIM, dtype=np.float32)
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
    n_parents = len(node["parents"])
    t = np.zeros((n_parents, STEP_DIM), dtype=np.float32)
    n_merge = len(MERGE_TYPES)
    if merge["type"] == "concat":
        fn = merge["functions"][0]
        t[:, 0] = 1.0
        fn_bits = np.zeros(len(FUNCTION_TYPES), dtype=np.float32)
        _function_types(fn, fn_bits)
        t[:, n_merge:-1] = fn_bits
        for k, (start, end) in enumerate(merge["parent_slices"]):
            t[k, -1] = _concat_usage(fn, start, end)
    else:
        # Agg: one function per parent, each sees the whole parent matrix, so the parent is always fully used
        t[:, MERGE_TYPES.index(merge["op"])] = 1.0
        for k, fn in enumerate(merge["functions"]):
            _function_types(fn, t[k, n_merge:-1])
        t[:, -1] = 1.0
    return t


# ---- pure latent path statistics


def _latent_paths(
    start: int,
    children: List[np.ndarray],
    step: np.ndarray,
    observed: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Statistics of all directed paths from ``start`` whose intermediate nodes are pure latent.

    Paths stop at the first observed node they reach. Nodes are in topological order (parents have smaller
    indices), so one forward sweep is exact. Path counts are tracked per path length so that the per-path mean of
    the 13 step dims can be averaged over paths without enumerating them (their number can be exponential).

    Returns
    -------
    n_paths : (n,) float64
        Number of such paths ending at each node.
    mean_sum : (n, 13) float64
        Sum over these paths of the mean step vector along the path.
    widest : (n,) float64
        Max over paths of the min step usage along the path (bottleneck usage), -1 if unreachable.
    shortest : (n,) float64
        Smallest hop count, inf if unreachable.
    """
    n = len(children)
    d13 = STEP_DIM - 1
    cnt = np.zeros((n, n + 1))  # cnt[v, L]: number of paths of length L ending at v
    vec = np.zeros((n, n + 1, d13))  # vec[v, L]: sum over those paths of the sum of their step vectors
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
        vec[ws, 1:] += vec[v, :-1][None] + cnt[v, :-1][None, :, None] * t[:, None, :d13]
        widest[ws] = np.maximum(widest[ws], np.minimum(widest[v], t[:, -1]))
        shortest[ws] = np.minimum(shortest[ws], shortest[v] + 1)
    lengths = np.arange(1, n + 1)
    n_paths = cnt[:, 1:].sum(axis=1)
    mean_sum = (vec[:, 1:] / lengths[None, :, None]).sum(axis=1)
    n_paths[start], mean_sum[start] = 0.0, 0.0
    widest[start], shortest[start] = -1.0, np.inf
    return n_paths, mean_sum, widest, shortest


# ---- record -> host-level projected graph


def encode_graph_record(record: Dict[str, Any], confounder_agg: str = "max") -> Dict[str, np.ndarray]:
    """Encodes one graph record into the host-level projected graph.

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
        - ``node_x`` (d + 1, 12): node vectors of the d kept columns in final order, then Y;
        - ``col_host`` (d + 1,): host index (into ``host_node``) of every column;
        - ``host_node`` (H,): DAG node index of every observed host;
        - ``host_edge_index`` (2, E), ``host_edge_type`` (E,), ``host_edge_attr`` (E, 16): ``->`` edges (cause,
          effect) and ``<->`` edges (stored once, smaller host index first) between hosts;
        - ``same_attr`` (H, 16): attribute of the ``==`` edges among the columns of each host;
        - ``version``, ``num_classes``.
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
    node_x = np.stack([_node_vector(f, converters[name]) for name, f in columns])
    col_dag_node = np.array([f["node"] for _, f in columns])

    observed = np.zeros(n, dtype=bool)
    observed[col_dag_node] = True
    host_node = np.flatnonzero(observed)
    host_of_node = np.full(n, -1)
    host_of_node[host_node] = np.arange(len(host_node))
    col_host = host_of_node[col_dag_node]

    # dense step vectors of the original DAG; unfitted (pruned) nodes have no observed descendant and are skipped
    step = np.zeros((n, n, STEP_DIM), dtype=np.float32)
    in_mean = np.zeros((n, STEP_DIM - 1), dtype=np.float32)
    children: List[List[int]] = [[] for _ in range(n)]
    for b, node in enumerate(nodes):
        if not node["fitted"] or not node["parents"]:
            continue
        t = _step_vectors(node)
        step[node["parents"], b] = t
        in_mean[b] = t[:, :-1].mean(axis=0)
        for p in node["parents"]:
            children[p].append(b)
    children_arr = [np.array(c, dtype=np.int64) for c in children]
    fitted = np.array([node["fitted"] for node in nodes])

    edges, types, attrs = [], [], []

    # -> edges: pure latent paths between observed hosts
    for s in host_node:
        n_paths, mean_sum, widest, shortest = _latent_paths(s, children_arr, step, observed)
        for t in np.flatnonzero(observed & (n_paths > 0)):
            attr = np.concatenate([mean_sum[t] / n_paths[t], [widest[t], shortest[t], np.log1p(n_paths[t])]])
            edges.append((host_of_node[s], host_of_node[t]))
            types.append(ET_PARENT)
            attrs.append(attr)

    # <-> edges: every pure latent node c contributes to all pairs of observed hosts it reaches
    conf: Dict[Tuple[int, int], List[np.ndarray]] = {}
    for c in np.flatnonzero(~observed & fitted):
        n_paths, mean_sum, widest, shortest = _latent_paths(c, children_arr, step, observed)
        reached = np.flatnonzero(observed & (n_paths > 0))
        for a_i, a in enumerate(reached):
            for b in reached[a_i + 1 :]:
                # pool the paths of both segments for the step dims; the channel is as strong as its weaker segment
                mean = (mean_sum[a] + mean_sum[b]) / (n_paths[a] + n_paths[b])
                stats = np.concatenate([mean, [min(widest[a], widest[b]), shortest[a] + shortest[b]]])
                conf.setdefault((host_of_node[a], host_of_node[b]), []).append(stats)
    for (ha, hb), per_c in conf.items():
        per_c = np.stack(per_c)
        usage = per_c[:, -2].max() if confounder_agg == "max" else per_c[:, -2].mean()
        attr = np.concatenate([per_c[:, :-2].mean(axis=0), [usage, per_c[:, -1].min(), np.log1p(len(per_c))]])
        edges.append((ha, hb))
        types.append(ET_CONF)
        attrs.append(attr)

    # == edges: mean of the host's incoming step dims (0 for roots), usage 1, 0 hops, 0 paths
    same_attr = np.zeros((len(host_node), EDGE_DIM), dtype=np.float32)
    same_attr[:, : STEP_DIM - 1] = in_mean[host_node]
    same_attr[:, STEP_DIM - 1] = 1.0

    return {
        "version": ENCODING_VERSION,
        "num_classes": int(record["dataset"]["num_classes"]),
        "node_x": node_x,
        "col_host": col_host.astype(np.int16),
        "host_node": host_node.astype(np.int16),
        "host_edge_index": np.array(edges, dtype=np.int16).reshape(-1, 2).T,
        "host_edge_type": np.array(types, dtype=np.int8),
        "host_edge_attr": np.array(attrs, dtype=np.float32).reshape(-1, EDGE_DIM),
        "same_attr": same_attr,
    }


# ---- host level -> column level


def to_column_graph(enc: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expands a host-level encoding to the column-level projected graph with all four edge types.

    Every host edge becomes one edge per pair of columns on the two hosts. ``->`` edges get a ``<-`` copy pointing
    from effect to cause, ``<->`` and ``==`` edges are added in both directions.

    Returns
    -------
    edge_index : (2, E) int64
        Source and target column of every edge (column d is Y).
    edge_type : (E,) int64
        Index into ``EDGE_TYPES``.
    edge_attr : (E, 16) float32
        Projected edge vector, shared by an edge and its reverse copy.
    """
    col_host = enc["col_host"].astype(np.int64)
    cols_of_host = [np.flatnonzero(col_host == h) for h in range(len(enc["host_node"]))]
    src, dst, etype, eattr = [], [], [], []

    def _add(i: np.ndarray, j: np.ndarray, r: int, attr: np.ndarray) -> None:
        src.append(i)
        dst.append(j)
        etype.append(np.full(len(i), r))
        eattr.append(np.broadcast_to(attr, (len(i), EDGE_DIM)))

    for (ha, hb), r, attr in zip(enc["host_edge_index"].T, enc["host_edge_type"], enc["host_edge_attr"]):
        i, j = np.meshgrid(cols_of_host[ha], cols_of_host[hb], indexing="ij")
        i, j = i.ravel(), j.ravel()
        if r == ET_PARENT:
            _add(i, j, ET_PARENT, attr)
            _add(j, i, ET_CHILD, attr)
        else:
            _add(i, j, ET_CONF, attr)
            _add(j, i, ET_CONF, attr)
    for h, cols in enumerate(cols_of_host):
        if len(cols) > 1:
            i, j = np.meshgrid(cols, cols, indexing="ij")
            mask = i != j
            _add(i[mask], j[mask], ET_SAME, enc["same_attr"][h])

    if not src:
        return np.zeros((2, 0), dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((0, EDGE_DIM), np.float32)
    edge_index = np.stack([np.concatenate(src), np.concatenate(dst)]).astype(np.int64)
    return edge_index, np.concatenate(etype).astype(np.int64), np.concatenate(eattr).astype(np.float32)


def expand_edge_direction(edge_attr: np.ndarray, edge_type: np.ndarray) -> np.ndarray:
    """Direction-aware 32-dim edge input (Encoding.md, step 3).

    ``->``: ``[x; 0]``, ``<-``: ``[0; x]``, ``<->`` and ``==``: ``[x; x]``. Works on numpy arrays and torch tensors.
    """
    first = (edge_type != ET_CHILD)[:, None]
    second = (edge_type != ET_PARENT)[:, None]
    zero = edge_attr * 0
    if isinstance(edge_attr, np.ndarray):
        return np.concatenate([np.where(first, edge_attr, zero), np.where(second, edge_attr, zero)], axis=1)
    import torch

    return torch.cat([torch.where(first, edge_attr, zero), torch.where(second, edge_attr, zero)], dim=1)
