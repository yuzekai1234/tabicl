"""Column-level graph of a graph_scm record and the column SSL labels derived from it (col_ssl_tasks.csv).

In graph_scm an SCM node is a latent matrix: one slice per column read from it (converter slices come first), then a
block of 1-32 latent dimensions. Each column's converter reads only its own slice and writes the converted value back;
a child node's function reads the whole parent matrix, with a per-dimension usage mask.

The column-level graph therefore has one vertex per column slice (including Y and columns deleted as constant), one
vertex per latent block, and a node without columns is a single latent vertex. Vertex x links to every vertex of a
child node v when v's function uses at least one of x's dimensions (concat: the single function over the
concatenated parents; aggregation: the function of that parent). Pruned (unfitted) nodes are left out: they were
never evaluated.

Labels, over the columns in TabICL order (kept features by ``final_idx``) then Y:

- ``hop``: shortest path length on the undirected skeleton, latent vertices counted (A, B, C, D with B, C latent is 3
  hops), ``0`` for two columns of the same SCM node (siblings by convention), ``HOP_DISCONNECTED`` if no path, -1 on
  the diagonal. Raw distances are stored; the K-class binning is done at load time;
- ``merge``: merge type of the column's node (``MERGE_TYPES``), -1 for root nodes;
- ``conv``: the column's own converter (``CONVERTERS``);
- ``func``: function type on a direct link (``FUNC_TYPES``): column i's slice is read by the function of column j's
  node or vice versa; for concat nodes this is the node's single function, for aggregation nodes the function of
  that parent. -1 for pairs without a direct link.

All labels are direction-free (pair labels symmetric).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MERGE_TYPES = ("concat", "sum", "product", "max", "logsumexp")
CONVERTERS = (
    "num_id",
    "num_kumar",
    "num_act",
    "cat_neighbor_id",
    "cat_neighbor_disc",
    "cat_neighbor_func",
    "cat_neighbor_int",
    "cat_softmax_id",
    "cat_softmax_disc",
    "cat_softmax_int",
)
FUNC_TYPES = ("mlp", "tree", "disc", "lin", "quad", "gp", "em", "prod")
HOP_DISCONNECTED = 1000  # stored hop value of column pairs without any path

COL_LABELS_VERSION = 1


@dataclass
class ColumnGraph:
    """Column-level graph of one record.

    Attributes
    ----------
    vert_node : list of int
        SCM node of every vertex.

    vert_name : list of str or None
        Feature name of a column vertex, None for a latent block.

    adj : list of set of int
        Undirected adjacency.

    children : list of set of int
        Directed adjacency (vertex -> vertices of child nodes whose function reads it).

    link_func : dict
        ``(parent vertex, child vertex) -> function type`` of every directed link.

    col_vertex : dict
        Feature name -> vertex.
    """

    vert_node: List[int] = field(default_factory=list)
    vert_name: List[Optional[str]] = field(default_factory=list)
    adj: List[set] = field(default_factory=list)
    children: List[set] = field(default_factory=list)
    link_func: Dict[Tuple[int, int], str] = field(default_factory=dict)
    col_vertex: Dict[str, int] = field(default_factory=dict)

    def _add_vertex(self, node: int, name: Optional[str]) -> int:
        self.vert_node.append(node)
        self.vert_name.append(name)
        self.adj.append(set())
        self.children.append(set())
        if name is not None:
            self.col_vertex[name] = len(self.vert_node) - 1
        return len(self.vert_node) - 1

    def distances_from(self, src: int) -> np.ndarray:
        """BFS hop distances from ``src`` on the undirected skeleton (``HOP_DISCONNECTED`` if unreachable)."""
        dist = np.full(len(self.adj), HOP_DISCONNECTED, dtype=np.int64)
        dist[src] = 0
        queue = deque([src])
        while queue:
            x = queue.popleft()
            for y in self.adj[x]:
                if dist[y] == HOP_DISCONNECTED:
                    dist[y] = dist[x] + 1
                    queue.append(y)
        return dist


def _used_mask(fn: Dict[str, Any], n_in: int) -> np.ndarray:
    used = fn.get("input_used")
    return np.ones(n_in, dtype=bool) if used is None else np.asarray(used, dtype=bool)


def build_column_graph(record: Dict[str, Any]) -> ColumnGraph:
    """Builds the column-level graph of a graph record (see the module docstring)."""
    nodes = record["nodes"]
    g = ColumnGraph()
    node_verts: List[List[Tuple[int, int, int]]] = [[] for _ in nodes]  # (vertex, start, end)
    for v, nd in enumerate(nodes):
        if not nd["fitted"]:
            continue
        end = 0
        for conv in nd["converters"]:
            s, e = conv["slice"]
            node_verts[v].append((g._add_vertex(v, conv["feature"]), s, e))
            end = max(end, e)
        if end < nd["width"] or not node_verts[v]:
            node_verts[v].append((g._add_vertex(v, None), end, nd["width"]))

    for v, nd in enumerate(nodes):
        if not nd["fitted"] or not nd["parents"]:
            continue
        merge = nd["merge"]
        if merge["type"] not in ("concat", "agg"):
            raise ValueError(f"node {v}: unknown merge type {merge['type']}")
        for k, p in enumerate(nd["parents"]):
            if not nodes[p]["fitted"]:
                continue
            fn = merge["functions"][0] if merge["type"] == "concat" else merge["functions"][k]
            off = merge["parent_slices"][k][0]
            used = _used_mask(fn, fn["in_features"])
            for x, s, e in node_verts[p]:
                if not used[off + s : off + e].any():
                    continue
                for y, _, _ in node_verts[v]:
                    g.adj[x].add(y)
                    g.adj[y].add(x)
                    g.children[x].add(y)
                    g.link_func[(x, y)] = fn["type"]
    return g


def tabicl_columns(record: Dict[str, Any]) -> List[str]:
    """Feature names in the order TabICL sees the columns (kept features by ``final_idx``), then Y."""
    d = record["dataset"]["d"]
    cols: List[Optional[str]] = [None] * (d + 1)
    for name, f in record["features"].items():
        if f["group"] == "y":
            cols[d] = name
        elif f.get("kept"):
            cols[f["final_idx"]] = name
    if any(c is None for c in cols):
        raise ValueError("record does not cover every column")
    return cols  # type: ignore[return-value]


def column_labels(record: Dict[str, Any], graph: Optional[ColumnGraph] = None) -> Dict[str, np.ndarray]:
    """SSL labels of one dataset over its d columns in TabICL order, then Y.

    Returns
    -------
    dict of ndarray
        ``merge`` (N,) int64, ``conv`` (N,) int64, ``hop`` (N, N) int16, ``func`` (N, N) int8 with N = d + 1.
    """
    g = graph if graph is not None else build_column_graph(record)
    nodes = record["nodes"]
    cols = tabicl_columns(record)
    N = len(cols)
    cv = np.array([g.col_vertex[c] for c in cols])
    cn = np.array([g.vert_node[x] for x in cv])

    merge = np.full(N, -1, dtype=np.int64)
    conv = np.full(N, -1, dtype=np.int64)
    converters = {c["feature"]: c for nd in nodes if nd["fitted"] for c in nd["converters"]}
    for i, name in enumerate(cols):
        m = nodes[cn[i]]["merge"]
        if m is not None:
            merge[i] = MERGE_TYPES.index("concat" if m["type"] == "concat" else m["op"])
        c = converters[name]
        conv[i] = CONVERTERS.index(f"{c['kind']}_{c['mode']}")

    hop = np.stack([g.distances_from(x)[cv] for x in cv])
    hop[cn[:, None] == cn[None, :]] = 0
    np.fill_diagonal(hop, -1)

    func = np.full((N, N), -1, dtype=np.int64)
    pos = {x: i for i, x in enumerate(cv)}
    for (x, y), t in g.link_func.items():
        if x in pos and y in pos:
            i, j = pos[x], pos[y]
            func[i, j] = func[j, i] = FUNC_TYPES.index(t)

    return {
        "merge": merge,
        "conv": conv,
        "hop": hop.astype(np.int16),
        "func": func.astype(np.int8),
    }


def same_node_diagnostics(record: Dict[str, Any], graph: Optional[ColumnGraph] = None) -> Dict[str, int]:
    """Counts about column pairs of the same SCM node (identifiability checks of the hop-0 class).

    Returns
    -------
    dict of int
        ``pairs`` (same-node column pairs), ``root`` (of them at root nodes), ``child_diff`` (whose sets of directly
        reading child vertices differ, i.e. downstream usage tells them apart), ``isolated`` (both columns have no
        neighbour at all, so only their joint distribution can reveal that they share a node).
    """
    g = graph if graph is not None else build_column_graph(record)
    cols = tabicl_columns(record)
    cv = [g.col_vertex[c] for c in cols]
    out = {"pairs": 0, "root": 0, "child_diff": 0, "isolated": 0}
    for a in range(len(cv)):
        for b in range(a + 1, len(cv)):
            x, y = cv[a], cv[b]
            if g.vert_node[x] != g.vert_node[y]:
                continue
            out["pairs"] += 1
            out["root"] += int(not record["nodes"][g.vert_node[x]]["parents"])
            out["child_diff"] += int(g.children[x] != g.children[y])
            out["isolated"] += int(not g.adj[x] and not g.adj[y])
    return out
