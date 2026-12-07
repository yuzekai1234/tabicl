"""Export raw structural labels of the SCM graphs in the format of ``train_gnn.py export --pair_repr``.

Upper-bound control for graph injection (docs/delevopment/Inject.md): instead of GNN representations, TabICL gets the
raw causal facts directly, so the injector does not depend on what the GNN chose to make linearly visible. Labels are
computed from the v6 encoding (``graph_enc/v6``: relations on the full DAG plus the projected graph).

Pair labels of an ordered pair (a, b) of observed SCM nodes (``pair_z``; the injector reads ``pair_z[a, y]`` as a
column's relation to Y and ``pair_z[a, b]`` as the relation of two columns):

    0-3    relation of a to b: a ancestor of b / b ancestor of a / confounded only / independent
    4-6    shortest directed path a -> b has 1 / 2 / >= 3 hops
    7-9    same for b -> a
    10-12  closest common ancestor at dist(c, a) + dist(c, b) = 2 / 3 / >= 4
    13-15  projected edge a -> b / b -> a / a <-> b (paths through pure latent nodes only)
    16     a and b share a direct observed child in the full DAG (spouses)
    17     a is in the Markov blanket of b in the full DAG restricted to observed nodes (parent / child / spouse)
    18     a is in the Markov blanket of b in the projected graph (adjacent or common projected child)
    19-21  directed distance a -> b / 8, b -> a / 8, common-ancestor distance / 16 (0 if none)
    22-23  a hosts Y, b hosts Y
    --- v2 only
    24-36  merge / function types on the causal paths between a and b (union of both directions, ``pair_fn``)
    37-42  strength of the projected edges a -> b, b -> a, a <-> b: bottleneck usage and log(1 + #paths) / 5

Node labels (``node_h``):

- v1 (``labels_v1``, ``--graph_dim 24``): ``node_h[a] = pair_z[a, y]``, i.e. the relation to Y again (``col_h`` and
  ``y_rel`` carry the same information and ``y_h`` is nearly constant);
- v2 (``labels_v2``, ``--graph_dim 43``): ``node_h[a]`` is the node's own 28-dim attribute vector ``node_s`` of the
  encoding (hosts Y, #columns, categorical share, is root, merge / function types, degrees, widths), zero-padded to
  the pair size. So ``col_h`` = the node's own attributes, ``y_rel`` = its relation to Y, ``y_h`` = Y's attributes.

Usage (on the server):
    python scripts/export_graph_labels.py --version 2 --split all --workers 48
"""

from __future__ import annotations

import argparse
import pickle
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from tabicl.prior.graph_lib._encoding import ENCODING_VERSION, ET_CONF, ET_PARENT, N_MECH, NODE_DIM

DATA_ROOT = Path("/data/yzk/tableicl")
ENC_ROOT = DATA_ROOT / "graph_enc" / f"v{ENCODING_VERSION}"
SPLITS = {
    "train": "clf_stage1_10k_gp16_graphs",
    "val": "clf_stage1_val_gp16_graphs",
    "test": "clf_stage1_test_gp16_graphs",
}
TOPO_DIM = 24
PAIR_DIMS = {1: TOPO_DIM, 2: TOPO_DIM + N_MECH + 6}  # 24 / 43
# projected edge attr: [13 mechanism dims, bottleneck usage, shortest hops, log(1 + #paths)]
_EDGE_USAGE, _EDGE_LOGN = N_MECH, N_MECH + 2


# ---- labels


def _hop_bins(d: np.ndarray) -> np.ndarray:
    """(H, H) hop counts (0 = none) -> (H, H, 3) one-hot of 1 / 2 / >= 3."""
    return np.stack([d == 1, d == 2, d >= 3], axis=-1)


def pair_labels(e: Dict[str, np.ndarray], version: int) -> np.ndarray:
    """(H, H, PAIR_DIMS[version]) float32 structural labels of one encoded graph (see module docstring)."""
    rel, dab = e["pair_rel"].astype(np.int64), e["pair_dir"].astype(np.int64)
    anc = e["pair_anc"].astype(np.int64)
    H = rel.shape[0]
    y = int(e["col_host"][-1])
    eye = np.eye(H, dtype=bool)
    f = np.zeros((H, H, PAIR_DIMS[version]), dtype=np.float32)

    f[..., 0:4] = (rel[..., None] == np.arange(4)) & (rel[..., None] >= 0)
    f[..., 4:7] = _hop_bins(dab)
    f[..., 7:10] = _hop_bins(dab.T)
    f[..., 10:13] = np.stack([anc == 2, anc == 3, anc >= 4], axis=-1)

    proj = np.zeros((H, H), dtype=bool)
    conf = np.zeros((H, H), dtype=bool)
    strength = np.zeros((H, H, 6), dtype=np.float32)
    for (s, t), et, attr in zip(e["edge_index"].T.astype(np.int64), e["edge_type"], e["edge_attr"]):
        usage, logn = attr[_EDGE_USAGE], attr[_EDGE_LOGN] / 5.0
        if et == ET_PARENT:
            proj[s, t] = True
            strength[s, t, 0:2] = usage, logn  # a -> b seen from a
            strength[t, s, 2:4] = usage, logn  # the same edge is b -> a seen from t
        elif et == ET_CONF:
            conf[s, t] = conf[t, s] = True
            strength[s, t, 4:6] = strength[t, s, 4:6] = usage, logn
    f[..., 13], f[..., 14], f[..., 15] = proj, proj.T, conf

    par = dab == 1  # direct DAG edge between observed nodes
    spouse = ((par.astype(np.int64) @ par.T.astype(np.int64)) > 0) & ~eye
    f[..., 16] = spouse
    f[..., 17] = par | par.T | spouse
    proj_spouse = ((proj.astype(np.int64) @ proj.T.astype(np.int64)) > 0) & ~eye
    f[..., 18] = proj | proj.T | conf | proj_spouse

    f[..., 19], f[..., 20], f[..., 21] = dab / 8.0, dab.T / 8.0, anc / 16.0
    f[y, :, 22] = 1.0
    f[:, y, 23] = 1.0

    if version >= 2:
        fn = e["pair_fn"].astype(bool)
        f[..., TOPO_DIM : TOPO_DIM + N_MECH] = fn | fn.transpose(1, 0, 2)
        f[..., TOPO_DIM + N_MECH :] = strength

    keep = np.zeros(f.shape[-1], dtype=bool)
    keep[22:24] = True
    f[eye] *= keep  # a node with itself: only the Y flags; the injector uses its "same node" / "same Y" vectors
    return f


def node_labels(e: Dict[str, np.ndarray], pair: np.ndarray, version: int) -> np.ndarray:
    """(H, PAIR_DIMS[version]) node labels (see module docstring)."""
    if version == 1:
        return pair[:, int(e["col_host"][-1])]
    node_s = e["node_s"].astype(np.float32)
    assert node_s.shape[1] == NODE_DIM <= pair.shape[-1]
    return np.pad(node_s, ((0, 0), (0, pair.shape[-1] - NODE_DIM)))


def _export_file(job: tuple, version: int) -> int:
    src, out = job
    if out.exists():
        return 0
    encs: List[Dict[str, np.ndarray]] = pickle.loads(src.read_bytes())
    assert encs[0]["version"] == ENCODING_VERSION, f"{src} has encoding v{encs[0]['version']}"
    rows = []
    for e in encs:
        pair = pair_labels(e, version)
        rows.append(
            {
                "node_h": torch.from_numpy(node_labels(e, pair, version)).half(),
                "pair_z": torch.from_numpy(pair).half(),
                "col_host": torch.from_numpy(e["col_host"].astype(np.int64)),
                "col_x": torch.from_numpy(e["col_x"]),
            }
        )
    tmp = out.with_suffix(".tmp")
    torch.save(rows, tmp)
    tmp.replace(out)
    return 1


# ---- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", type=int, choices=list(PAIR_DIMS), default=2)
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="all")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--name", default=None, help="export dir under gnn_emb/ (default labels_v<version>)")
    args = parser.parse_args()

    name = args.name or f"labels_v{args.version}"
    print(f"{name}: graph_dim = {PAIR_DIMS[args.version]}", flush=True)
    splits = list(SPLITS) if args.split == "all" else [args.split]
    for split in splits[::-1]:  # small splits first
        src_dir = ENC_ROOT / SPLITS[split]
        dst = DATA_ROOT / "gnn_emb" / name / SPLITS[split]
        dst.mkdir(parents=True, exist_ok=True)
        jobs = [(f, dst / f.name.replace("_enc.pkl", ".pt")) for f in sorted(src_dir.glob("batch_*_enc.pkl"))]
        with Pool(args.workers) as pool:
            n = sum(pool.imap_unordered(partial(_export_file, version=args.version), jobs, chunksize=8))
        print(f"{split}: wrote {n} / {len(jobs)} files to {dst}", flush=True)


if __name__ == "__main__":
    main()
