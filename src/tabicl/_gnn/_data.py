"""Loading of encoded SCM graphs (``scripts/encode_graphs.py``) as dense padded batches for the GNN.

SCM-level graphs are tiny (at most 32 nodes, about 6 on average), so a batch is stored as dense tensors padded to the
largest graph of the batch: adjacency and edge vectors are ``(B, 3, H, H)`` with ``[b, r, target, source]`` indexing,
i.e. ``adj[b, r, a, s]`` means that node ``s`` sends a message to node ``a`` through an edge of type ``r``.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from tabicl.prior.graph_lib._encoding import (
    EDGE_DIM,
    ENCODING_VERSION,
    ET_CHILD,
    ET_CONF,
    ET_PARENT,
    N_MECH,
    NODE_DIM,
)


class EncodedGraphFiles(Dataset):
    """One item = all encoded graphs of one prior batch file (``batch_XXXXXX_enc.pkl``, usually 64 graphs).

    Reading whole files keeps disk access sequential; use the DataLoader ``batch_size`` to group several files and
    ``collate_graphs`` to build the dense batch.

    Parameters
    ----------
    dirs : sequence of Path
        Encoded dirs (``graph_enc/v<version>/<prior dir name>``).

    max_files : int, optional
        Use only the first ``max_files`` batch files of each dir.
    """

    def __init__(self, dirs: Sequence[Path], max_files: int | None = None):
        self.files: List[Path] = []
        for d in dirs:
            files = sorted(Path(d).glob("batch_*_enc.pkl"))[:max_files]
            assert files, f"no encoded batches in {d}"
            self.files.extend(files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> List[Dict[str, np.ndarray]]:
        encs = pickle.loads(self.files[idx].read_bytes())
        assert encs[0]["version"] == ENCODING_VERSION, f"{self.files[idx]} has encoding v{encs[0]['version']}"
        return encs


def collate_graphs(items: List[List[Dict[str, np.ndarray]]]) -> Dict[str, torch.Tensor]:
    """Builds a dense padded batch from a list of files (or a list of single-graph lists).

    Returns
    -------
    dict of tensors
        - ``node_s`` (B, H, 17), ``node_mask`` (B, H) bool: SCM node vectors and validity of each padded slot;
        - ``adj`` (B, 3, H, H) bool, ``edge_attr`` (B, 3, H, H, 16): edges in ``[b, r, target, source]`` layout, with
          ``<-`` edges added as reverse copies of ``->`` and ``<->`` edges in both directions;
        - ``pair_rel`` (B, H, H) long (-1 on the diagonal and padding), ``pair_dir`` / ``pair_anc`` (B, H, H) long,
          ``pair_fn`` (B, H, H, 13) float: self-supervised pair targets.
    """
    encs = [e for item in items for e in item]
    B = len(encs)
    H = max(len(e["host_node"]) for e in encs)
    node_s = torch.zeros(B, H, NODE_DIM)
    node_mask = torch.zeros(B, H, dtype=torch.bool)
    adj = torch.zeros(B, 3, H, H, dtype=torch.bool)
    edge_attr = torch.zeros(B, 3, H, H, EDGE_DIM)
    pair_rel = torch.full((B, H, H), -1, dtype=torch.long)
    pair_dir = torch.zeros(B, H, H, dtype=torch.long)
    pair_anc = torch.zeros(B, H, H, dtype=torch.long)
    pair_fn = torch.zeros(B, H, H, N_MECH)
    for b, e in enumerate(encs):
        h = len(e["host_node"])
        node_s[b, :h] = torch.from_numpy(e["node_s"])
        node_mask[b, :h] = True
        src = torch.from_numpy(e["edge_index"][0].astype(np.int64))
        dst = torch.from_numpy(e["edge_index"][1].astype(np.int64))
        etype = torch.from_numpy(e["edge_type"].astype(np.int64))
        attr = torch.from_numpy(e["edge_attr"])
        par, conf = etype == ET_PARENT, etype == ET_CONF
        # ->: cause sends to effect; <-: effect sends to cause with the same vector; <->: both directions
        for r, s, t, m in [
            (ET_PARENT, src, dst, par),
            (ET_CHILD, dst, src, par),
            (ET_CONF, src, dst, conf),
            (ET_CONF, dst, src, conf),
        ]:
            adj[b, r, t[m], s[m]] = True
            edge_attr[b, r, t[m], s[m]] = attr[m]
        pair_rel[b, :h, :h] = torch.from_numpy(e["pair_rel"].astype(np.int64))
        pair_dir[b, :h, :h] = torch.from_numpy(e["pair_dir"].astype(np.int64))
        pair_anc[b, :h, :h] = torch.from_numpy(e["pair_anc"].astype(np.int64))
        pair_fn[b, :h, :h] = torch.from_numpy(e["pair_fn"].astype(np.float32))
    return {
        "node_s": node_s,
        "node_mask": node_mask,
        "adj": adj,
        "edge_attr": edge_attr,
        "pair_rel": pair_rel,
        "pair_dir": pair_dir,
        "pair_anc": pair_anc,
        "pair_fn": pair_fn,
    }
