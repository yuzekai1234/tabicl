"""Checks the two-level graph encoding (tabicl.prior.graph_lib._encoding) and the SCM-level GNN on a hand-built record.

DAG (L = pure latent, O = observed, in brackets the columns read from the node):

    0 (L) -> 1 (O: x_a)        0 -> 2 (L: x_d, deleted as constant)
    1 -> 3, 2 -> 3 (O: x_b, x_c)        2 -> 4, 3 -> 4 (O: y)        2 -> 5 (O: x_e)        6 (O: x_f, isolated root)

Observed nodes 1, 3, 4, 5, 6 become SCM nodes 0..4 (ordered by DAG index).
"""

import numpy as np
import torch

from tabicl._gnn import GraphSSL, collate_graphs, symmetrize_edges
from tabicl.prior.graph_lib._encoding import (
    ET_CHILD,
    ET_CONF,
    ET_PARENT,
    FUNCTION_TYPES,
    MERGE_TYPES,
    N_MERGE,
    NODE_CAT_SHARE,
    NODE_FUNC,
    NODE_IS_ROOT,
    NODE_IS_Y,
    NODE_MERGE,
    NODE_N_CHILDREN,
    NODE_N_OBS_CHILDREN,
    NODE_N_OBS_PARENTS,
    NODE_N_PARENTS,
    NODE_OBS_CHILD_WIDTHS,
    NODE_OBS_PARENT_WIDTHS,
    NODE_WIDTH,
    REL_A_ANC,
    REL_B_ANC,
    REL_CONF,
    REL_INDEP,
    encode_graph_record,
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


def _concat(parent_slices, fn):
    return {"type": "concat", "op": None, "parent_slices": parent_slices, "functions": [fn]}


def _record():
    nodes = [
        {"parents": [], "fitted": True, "width": 2, "converters": [], "merge": None},
        {"parents": [0], "fitted": True, "width": 2, "converters": [_conv("x_a", "num", "id")], "merge": _concat([[0, 2]], _fn("lin", 2))},
        {
            "parents": [0],
            "fitted": True, "width": 2,
            "converters": [_conv("x_d", "num", "id")],
            "merge": {"type": "agg", "op": "sum", "parent_slices": [[0, 2]], "functions": [_fn("tree", 2, [1, 1])]},
        },
        {
            "parents": [1, 2],
            "fitted": True, "width": 3,
            "converters": [_conv("x_b", "cat", "neighbor_id"), _conv("x_c", "num", "kumar")],
            # 4 of the 8 splits are made on parent 1's dims -> usage 0.5 for both incoming edges
            "merge": _concat([[0, 2], [2, 4]], _fn("tree", 4, [3, 1, 0, 4])),
        },
        {
            "parents": [2, 3],
            "fitted": True, "width": 2,
            "converters": [_conv("y_0", "cat", "softmax_disc")],
            "merge": {
                "type": "agg",
                "op": "max",
                "parent_slices": [[0, 2], [0, 3]],
                "functions": [_fn("lin", 2), _fn("prod", 3, children=[_fn("mlp", 3), _fn("quad", 3, [1, 0, 0])])],
            },
        },
        {"parents": [2], "fitted": True, "width": 1, "converters": [_conv("x_e", "num", "id")], "merge": _concat([[0, 2]], _fn("lin", 2))},
        {"parents": [], "fitted": True, "width": 1, "converters": [_conv("x_f", "num", "id")], "merge": None},
    ]
    features = {
        "x_a": {"group": "x", "cat_size": 0, "node": 1, "kept": True, "final_idx": 1},
        "x_b": {"group": "x", "cat_size": 3, "node": 3, "kept": True, "final_idx": 0},
        "x_c": {"group": "x", "cat_size": 0, "node": 3, "kept": True, "final_idx": 2},
        "x_d": {"group": "x", "cat_size": 0, "node": 2, "kept": False, "final_idx": -1},
        "x_e": {"group": "x", "cat_size": 0, "node": 5, "kept": True, "final_idx": 3},
        "x_f": {"group": "x", "cat_size": 0, "node": 6, "kept": True, "final_idx": 4},
        "y_0": {"group": "y", "cat_size": 2, "node": 4},
    }
    return {"n_nodes": 7, "nodes": nodes, "features": features, "dataset": {"d": 5, "num_classes": 2}}


def _edges(enc):
    """Projected edges keyed by (DAG node, DAG node, type)."""
    host = enc["host_node"]
    return {
        (int(host[a]), int(host[b]), int(r)): attr
        for (a, b), r, attr in zip(enc["edge_index"].T, enc["edge_type"], enc["edge_attr"])
    }


def test_columns_and_nodes():
    enc = encode_graph_record(_record())
    assert enc["host_node"].tolist() == [1, 3, 4, 5, 6]
    assert enc["col_host"].tolist() == [1, 0, 1, 3, 4, 2]
    x = enc["col_x"]
    assert x.shape == (6, 12) and x[:, 0].tolist() == [0, 0, 0, 0, 0, 1]
    assert np.argmax(x[0, 2:]) == 3 + 0  # x_b: neighbor_id
    assert np.argmax(x[2, 2:]) == 1  # x_c: kumar

    s = enc["node_s"]
    assert s.shape == (5, 28)
    assert s[:, NODE_IS_Y].tolist() == [0, 0, 1, 0, 0]
    assert s[:, NODE_IS_ROOT].tolist() == [0, 0, 0, 0, 1]
    np.testing.assert_allclose(s[:, NODE_CAT_SHARE], [0, 0.5, 1, 0, 0])
    np.testing.assert_allclose(s[1, 1], np.log(3) / np.log(101), rtol=1e-6)  # 2 columns on node 3
    # node 4: max merge, functions lin (edge from 2) and prod(mlp, quad) (edge from 3), averaged over the two edges
    assert s[2, NODE_MERGE].tolist() == [0, 0, 0, 1, 0]
    func = dict(zip(FUNCTION_TYPES, s[2, NODE_FUNC]))
    assert func["lin"] == func["prod"] == func["mlp"] == func["quad"] == 0.5 and func["tree"] == 0
    assert not s[4, 4:NODE_WIDTH].any() and s[4, NODE_WIDTH] == 1 / 32  # root: no incoming edges, width 1
    # DAG degrees: node 3 has parents 1 and 2 and child 4; the isolated root 6 has none
    np.testing.assert_allclose(s[1, NODE_N_PARENTS], np.log(3) / np.log(32), rtol=1e-6)
    np.testing.assert_allclose(s[1, NODE_N_CHILDREN], np.log(2) / np.log(32), rtol=1e-6)
    # of those, parent 1 and child 4 are observed (parent 2 is latent); node 1 has only the latent parent 0
    np.testing.assert_allclose(s[1, [NODE_N_OBS_PARENTS, NODE_N_OBS_CHILDREN]], np.log(2) / np.log(32), rtol=1e-6)
    assert s[0, NODE_N_OBS_PARENTS] == 0 and s[0, NODE_N_OBS_CHILDREN] > 0
    # widths: node 3 has the observed parent 1 (width 2) and child 4 (width 2); node 4 the observed parent 3 (width 3)
    w2, w3 = 2 / 32, 3 / 32
    np.testing.assert_allclose(s[1, NODE_OBS_PARENT_WIDTHS], [w2, w2**2, w2**3], rtol=1e-6)
    np.testing.assert_allclose(s[1, NODE_OBS_CHILD_WIDTHS], [w2, w2**2, w2**3], rtol=1e-6)
    np.testing.assert_allclose(s[2, NODE_OBS_PARENT_WIDTHS], [w3, w3**2, w3**3], rtol=1e-6)
    assert s[1, NODE_WIDTH] == np.float32(w3)


def test_projected_edges():
    edges = _edges(encode_graph_record(_record()))
    directed = {k[:2]: v for k, v in edges.items() if k[2] == ET_PARENT}
    # 1 -> 4 only goes through the observed node 3, so it is not a projected edge
    assert set(directed) == {(1, 3), (3, 4)}
    a = directed[(1, 3)]
    assert a[MERGE_TYPES.index("concat")] == 1 and a[N_MERGE + FUNCTION_TYPES.index("tree")] == 1
    np.testing.assert_allclose(a[13:], [0.5, 1, np.log(2)], rtol=1e-6)

    conf = {k[:2]: v for k, v in edges.items() if k[2] == ET_CONF}
    assert set(conf) == {(1, 3), (1, 4), (3, 4), (1, 5), (3, 5), (4, 5)}
    # c = 0 only: segments 0->1 (usage 1) and 0->2->3 (usage min(1, 0.5)), 1 + 2 hops
    np.testing.assert_allclose(conf[(1, 3)][13:], [0.5, 3, np.log(2)], rtol=1e-6)
    # c = 0 (0->2->3, 0->2->4: 4 hops) and c = 2 (2->3, 2->4: 2 hops)
    np.testing.assert_allclose(conf[(3, 4)][13:], [0.5, 2, np.log(3)], rtol=1e-6)


def test_pair_targets():
    enc = encode_graph_record(_record())
    rel, dist, anc, fn = enc["pair_rel"], enc["pair_dir"], enc["pair_anc"], enc["pair_fn"]
    # SCM nodes 0..4 = DAG nodes 1, 3, 4, 5, 6
    assert rel[0, 2] == REL_A_ANC and rel[2, 0] == REL_B_ANC
    assert dist[0, 2] == 2  # 1 -> 3 -> 4: the full DAG may pass observed nodes
    assert dist[2, 0] == 0
    assert rel[0, 3] == REL_CONF and anc[0, 3] == 3  # common ancestor 0: 0->1 and 0->2->5
    assert anc[1, 2] == 2  # 2 -> 3 and 2 -> 4
    assert (rel[4, :4] == REL_INDEP).all() and (anc[4] == 0).all()
    assert (np.diag(rel) == -1).all()
    # paths 1 -> 3 -> 4: concat + tree, then max + prod(mlp, quad)
    seen = {name for name, bit in zip(MERGE_TYPES + FUNCTION_TYPES, fn[0, 2]) if bit}
    assert seen == {"concat", "tree", "max", "prod", "mlp", "quad"}


def test_gnn_batch_and_ssl():
    enc = encode_graph_record(_record())
    batch = collate_graphs([[enc, enc]])
    # adj is [target, source]: edge 1 -> 3 is SCM 0 -> 1, its reverse copy 1 -> 0
    assert batch["adj"][0, ET_PARENT, 1, 0] and batch["adj"][0, ET_CHILD, 0, 1]
    assert batch["adj"][0, ET_CONF, 1, 0] and batch["adj"][0, ET_CONF, 0, 1]
    assert batch["adj"].sum() == 2 * (2 * 2 + 2 * 6)

    torch.manual_seed(0)
    model = GraphSSL(d=16, n_layers=2)
    loss, metrics = model(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in model.encoder.parameters())
    assert model.embed(batch).shape == (2, 5, 16)


def test_symmetric_edges():
    enc = encode_graph_record(_record())
    batch = collate_graphs([[enc]])
    adj, attr = symmetrize_edges(batch["adj"], batch["edge_attr"])
    assert adj.shape == (1, 1, 5, 5) and attr.shape == (1, 1, 5, 5, 48)
    # 6 connected SCM node pairs (the isolated root 6 has none), each one pair of edges
    assert adj.sum() == 12 and torch.equal(adj[0, 0], adj[0, 0].T)
    # edge 1 -> 3 is SCM 0 -> 1 (stored at [target 1, source 0]): forward block, no backward block, confounded by 0
    fwd, rev = attr[0, 0, 1, 0], attr[0, 0, 0, 1]
    assert fwd[:16].abs().sum() > 0 and fwd[16:32].abs().sum() == 0 and fwd[32:].abs().sum() > 0
    assert torch.equal(rev[:16], fwd[16:32]) and torch.equal(rev[16:32], fwd[:16]) and torch.equal(rev[32:], fwd[32:])

    torch.manual_seed(0)
    model = GraphSSL(d=16, n_layers=2, edge_mode="symmetric")
    loss, _ = model(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in model.encoder.parameters())


def test_symmetric_pair_targets():
    from tabicl._gnn._ssl import symmetric_pair_targets

    batch = collate_graphs([[encode_graph_record(_record())]])
    rel, dist, fn = symmetric_pair_targets(batch)
    assert torch.equal(rel, rel.transpose(1, 2)) and torch.equal(dist, dist.transpose(1, 2))
    assert torch.equal(fn, fn.transpose(1, 2))
    # SCM 0..4 = DAG 1, 3, 4, 5, 6: 1 ~> 4 is a causal path of length 2 (direction no longer matters)
    assert rel[0, 0, 2] == rel[0, 2, 0] == 0 and dist[0, 2, 0] == 2
    assert rel[0, 0, 3] == 1  # DAG 1 and 5 only share the latent cause 0
    assert (rel[0, 4, :4] == 2).all()  # isolated root
    assert (rel[0].diagonal() == -1).all()


def test_path_sum():
    edges = _edges(encode_graph_record(_record()))
    # <-> (1, 3) through c = 0: segment 0 -> 1 (concat, lin) plus segment 0 -> 2 -> 3 (sum, tree; concat, tree)
    mech = dict(zip(MERGE_TYPES + FUNCTION_TYPES, edges[(1, 3, ET_CONF)][:13]))
    assert mech["concat"] == 2 and mech["sum"] == 1 and mech["tree"] == 2 and mech["lin"] == 1
    assert sum(mech.values()) == 6  # 3 steps, one merge and one function each


def test_nbf_pair_decoder():
    enc = encode_graph_record(_record())
    batch = collate_graphs([[enc, enc]])
    torch.manual_seed(0)
    model = GraphSSL(d=16, n_layers=2, nbf_layers=2)
    loss, metrics = model(batch)
    assert torch.isfinite(loss) and "pair/fn_exact" in metrics
    loss.backward()
    assert model.nbf_query.grad is not None and all(p.grad is not None for p in model.nbf_layers.parameters())

    model.eval()
    h, e, adj = model.encoder(batch["node_s"], batch["adj"], batch["edge_attr"], return_edges=True)
    states = model.nbf_states(h, e, adj, batch["node_mask"])
    assert states.shape == (2, 5, 5, 16)
    z = model.pair_repr_full(batch)
    assert torch.allclose(z, z.transpose(1, 2), atol=1e-5)  # pair representation is direction-free


def test_clean_view():
    batch = collate_graphs([[encode_graph_record(_record())] * 2])
    torch.manual_seed(0)
    model = GraphSSL(d=16, n_layers=2, nbf_layers=2, clean_view=True)
    loss, metrics = model(batch)
    assert torch.isfinite(loss) and {"loss_link", "link/dropped_acc", "link/no_edge_acc"} <= set(metrics)
    loss.backward()


def test_link_refine():
    batch = collate_graphs([[encode_graph_record(_record())] * 2])
    torch.manual_seed(0)
    model = GraphSSL(d=16, n_layers=2, nbf_layers=2, clean_view=True, link_refine=2)
    model.p_edge = 0.5  # make sure some edges are dropped in the tiny graph
    loss, metrics = model(batch)
    assert torch.isfinite(loss) and "link/dropped_acc" in metrics
    loss.backward()
    assert model.link_refine[1][0].weight.grad is not None


def test_transe_module():
    batch = collate_graphs([[encode_graph_record(_record())] * 2])
    torch.manual_seed(0)
    model = GraphSSL(d=16, n_layers=2, nbf_layers=2, clean_view=True, transe_layers=2, link_refine=1)
    model.p_edge = 0.5
    loss, metrics = model(batch)
    assert torch.isfinite(loss) and "link/dropped_acc" in metrics
    loss.backward()
    assert model.transe_rel.grad is not None and model.transe_rel.grad.abs().sum() > 0


def test_residual_pair_features():
    from tabicl._gnn._ssl import residual_pair_features
    from tabicl.prior.graph_lib._encoding import ET_PARENT, N_MECH

    batch = collate_graphs([[encode_graph_record(_record())]])
    adj = batch["adj"]
    # nothing dropped: no node misses anything, so no pair is a candidate
    assert residual_pair_features(batch, adj)[..., 0].sum() == 0
    # everything dropped: every direct edge is a candidate (orientation-free, so both [a, b] and [b, a])
    direct = adj[:, ET_PARENT] & (batch["edge_attr"][:, ET_PARENT, ..., N_MECH + 1] < 1.5)
    f = residual_pair_features(batch, torch.zeros_like(adj))
    assert direct.any() and (f[..., 0][direct | direct.transpose(1, 2)] == 1).all()
    assert torch.equal(f, f.transpose(1, 2))
    model = GraphSSL(d=16, n_layers=2, nbf_layers=2, clean_view=True, link_residual=True)
    model.p_edge = 0.5
    loss, _ = model(collate_graphs([[encode_graph_record(_record())] * 2]))
    loss.backward()
    assert model.link_residual[0].weight.grad is not None
