"""Checks the offline graph encoding (tabicl.prior.graph_lib._encoding) on a small hand-built record.

DAG (L = pure latent, O = observed):

    0 (L) -> 1 (O: x_a)      0 -> 2 (L)      1 -> 3, 2 -> 3 (O: x_b, x_c)      2 -> 4, 3 -> 4 (O: y)
"""

import numpy as np

from tabicl.prior.graph_lib._encoding import (
    ET_CHILD,
    ET_CONF,
    ET_PARENT,
    ET_SAME,
    encode_graph_record,
    expand_edge_direction,
    to_column_graph,
)


def _fn(type_, in_features, usage=None, children=None):
    fn = {"type": type_, "in_features": in_features, "out_features": 1, "fitted": True}
    if usage is not None:
        fn["input_usage"] = np.array(usage, dtype=np.float32)
    if children is not None:
        fn["children"] = children
    return fn


def _conv(feature, kind, mode):
    return {"feature": feature, "kind": kind, "mode": mode}


def _record():
    nodes = [
        {"parents": [], "fitted": True, "converters": [], "merge": None},
        {
            "parents": [0],
            "fitted": True,
            "converters": [_conv("x_a", "num", "id")],
            "merge": {"type": "concat", "op": None, "parent_slices": [[0, 2]], "functions": [_fn("lin", 2)]},
        },
        {
            "parents": [0],
            "fitted": True,
            "converters": [],
            "merge": {"type": "agg", "op": "sum", "parent_slices": [[0, 2]], "functions": [_fn("tree", 2, [1, 1])]},
        },
        {
            "parents": [1, 2],
            "fitted": True,
            "converters": [_conv("x_b", "cat", "neighbor_id"), _conv("x_c", "num", "kumar")],
            # 4 of the 8 splits are made on parent 1's dims -> usage 0.5 for both incoming edges
            "merge": {
                "type": "concat",
                "op": None,
                "parent_slices": [[0, 2], [2, 4]],
                "functions": [_fn("tree", 4, [3, 1, 0, 4])],
            },
        },
        {
            "parents": [2, 3],
            "fitted": True,
            "converters": [_conv("y_0", "cat", "softmax_disc")],
            "merge": {
                "type": "agg",
                "op": "max",
                "parent_slices": [[0, 2], [0, 3]],
                "functions": [_fn("lin", 2), _fn("prod", 3, children=[_fn("mlp", 3), _fn("quad", 3, [1, 0, 0])])],
            },
        },
    ]
    features = {
        "x_a": {"group": "x", "cat_size": 0, "node": 1, "kept": True, "final_idx": 1},
        "x_b": {"group": "x", "cat_size": 3, "node": 3, "kept": True, "final_idx": 0},
        "x_c": {"group": "x", "cat_size": 0, "node": 3, "kept": True, "final_idx": 2},
        "x_d": {"group": "x", "cat_size": 0, "node": 2, "kept": False, "final_idx": -1},  # deleted: node 2 stays latent
        "y_0": {"group": "y", "cat_size": 2, "node": 4},
    }
    return {"n_nodes": 5, "nodes": nodes, "features": features, "dataset": {"d": 3, "num_classes": 2}}


def _host_edges(enc):
    host_node = enc["host_node"]
    return {
        (int(host_node[a]), int(host_node[b]), int(r)): attr
        for (a, b), r, attr in zip(enc["host_edge_index"].T, enc["host_edge_type"], enc["host_edge_attr"])
    }


def test_nodes():
    enc = encode_graph_record(_record())
    x = enc["node_x"]
    assert x.shape == (4, 12)
    assert x[:, 0].tolist() == [0, 0, 0, 1]  # only the last node is Y
    np.testing.assert_allclose(x[0, 1], np.log(3) / np.log(200), rtol=1e-6)
    assert np.argmax(x[0, 2:]) == 3 + 0  # x_b: neighbor_id
    assert np.argmax(x[1, 2:]) == 0  # x_a: id
    assert np.argmax(x[2, 2:]) == 1  # x_c: kumar
    assert np.argmax(x[3, 2:]) == 3 + 5  # y: softmax_disc
    assert enc["host_node"][enc["col_host"]].tolist() == [3, 1, 3, 4]


def test_directed_edges():
    edges = _host_edges(encode_graph_record(_record()))
    directed = {k: v for k, v in edges.items() if k[2] == ET_PARENT}
    # 1 -> 4 only goes through the observed node 3, so it is not an edge
    assert set(directed) == {(1, 3, ET_PARENT), (3, 4, ET_PARENT)}
    a = directed[(1, 3, ET_PARENT)]
    assert a[0] == 1 and a[5 + 1] == 1  # concat, tree
    np.testing.assert_allclose(a[13:], [0.5, 1, np.log(2)], rtol=1e-6)
    b = directed[(3, 4, ET_PARENT)]
    assert b[3] == 1  # max
    assert b[5:13].tolist() == [1, 0, 0, 0, 1, 0, 0, 1]  # prod with its mlp and quad children
    np.testing.assert_allclose(b[13:], [1, 1, np.log(2)], rtol=1e-6)


def test_confounder_edges():
    edges = _host_edges(encode_graph_record(_record()))
    conf = {k[:2]: v for k, v in edges.items() if k[2] == ET_CONF}
    assert set(conf) == {(1, 3), (1, 4), (3, 4)}
    # c = 0 only: segments 0->1 (usage 1) and 0->2->3 (usage min(1, 0.5)), 1 + 2 hops
    np.testing.assert_allclose(conf[(1, 3)][13:], [0.5, 3, np.log(2)], rtol=1e-6)
    # c = 0 (0->2->3, 0->2->4: 4 hops) and c = 2 (2->3, 2->4: 2 hops)
    np.testing.assert_allclose(conf[(3, 4)][13:], [0.5, 2, np.log(3)], rtol=1e-6)
    np.testing.assert_allclose(conf[(1, 4)][13:], [1, 3, np.log(2)], rtol=1e-6)


def test_column_graph():
    enc = encode_graph_record(_record())
    edge_index, edge_type, edge_attr = to_column_graph(enc)
    counts = np.bincount(edge_type, minlength=4)
    assert counts.tolist() == [4, 4, 10, 2]
    pairs = {(int(i), int(j), int(r)) for (i, j), r in zip(edge_index.T, edge_type)}
    assert (1, 0, ET_PARENT) in pairs and (0, 1, ET_CHILD) in pairs  # x_a -> x_b and its reverse
    assert (0, 2, ET_SAME) in pairs and (2, 0, ET_SAME) in pairs
    same = edge_attr[edge_type == ET_SAME][0]
    # host 3 has two concat/tree incoming edges
    assert same[0] == 1 and same[6] == 1 and same[13] == 1 and same[14] == 0

    x32 = expand_edge_direction(edge_attr, edge_type)
    assert x32.shape == (len(edge_type), 32)
    assert np.all(x32[edge_type == ET_PARENT, 16:] == 0)
    assert np.all(x32[edge_type == ET_CHILD, :16] == 0)
    conf = x32[edge_type == ET_CONF]
    assert np.array_equal(conf[:, :16], conf[:, 16:])
