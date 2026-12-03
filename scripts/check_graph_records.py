"""Sanity checks for the graph records saved with ``python -m tabicl.prior --save_graphs True``.

Usage (on the server):
    # recording must not change the generated data (same seeds -> identical X / y / d)
    python scripts/check_graph_records.py determinism --n_batches 3 --batch_size 8

    # saved records must line up with the saved batches
    python scripts/check_graph_records.py validate --dir /shared/users/yzk/tableicl/prior/<dir>
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch

from tabicl.prior._dataset import GraphPrior
from tabicl.prior._genload import sparse2dense
from tabicl.prior.graph_lib._config import PriorConfig


# ---- determinism


def _gen(record: bool, seed: int, batch_size: int, max_seq_len: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    prior = GraphPrior(batch_size=batch_size, batch_size_per_gp=batch_size, max_seq_len=max_seq_len,
                       config=PriorConfig(), n_jobs=1, record_graphs=record)
    return prior.get_batch()


def check_determinism(n_batches: int, batch_size: int, max_seq_len: int) -> None:
    for seed in range(n_batches):
        a = _gen(False, seed, batch_size, max_seq_len)
        b = _gen(True, seed, batch_size, max_seq_len)
        same = all(torch.equal(x, y) for x, y in zip(a[:5], b[:5]))
        n_rec = len(pickle.loads(b[5]))
        print(f"seed={seed}: identical={same}, records={n_rec}/{batch_size}")
        assert same, "recording graphs changed the generated data"
        assert n_rec == batch_size
    print("determinism OK")


# ---- validation of a saved prior dir


def _check_record(rec: dict, X: torch.Tensor, d: int) -> list[str]:
    errs = []
    feats = rec["features"]
    ys = [f for f in feats.values() if f["group"] == "y"]
    if len(ys) != 1:
        errs.append(f"{len(ys)} y features")
    xs = [f for f in feats.values() if f["group"] == "x"]
    kept = sorted(f["final_idx"] for f in xs if f["kept"])
    if kept != list(range(d)):
        errs.append(f"final_idx {kept[:5]}... does not cover 0..{d - 1}")
    n_nodes = rec["n_nodes"]
    for f in feats.values():
        node = rec["nodes"][f["node"]]
        if not (0 <= f["node"] < n_nodes and node["fitted"]):
            errs.append(f"feature on invalid/unfitted node {f['node']}")
    # categorical columns can have at most cat_size distinct values; this catches a wrong column mapping
    for f in xs:
        if f["kept"] and f["cat_size"] > 1:
            n_unique = len(torch.unique(X[:, f["final_idx"]]))
            if n_unique > f["cat_size"]:
                errs.append(f"cat column {f['final_idx']} has {n_unique} > cat_size={f['cat_size']} values")
    for i, node in enumerate(rec["nodes"]):
        if any(p >= i for p in node["parents"]):
            errs.append(f"node {i} has a parent with index >= {i}")
    return errs


def validate_dir(prior_dir: Path, max_batches: int) -> None:
    graph_files = sorted(prior_dir.glob("batch_*_graphs.pkl"))[:max_batches]
    assert graph_files, f"no graph files in {prior_dir}"
    n_ds, n_bad, sizes, num_unique = 0, 0, [], []
    for gf in graph_files:
        batch = torch.load(gf.with_name(gf.name.replace("_graphs.pkl", ".pt")), weights_only=True)
        raw = gf.read_bytes()
        records = pickle.loads(raw)
        B, d, seq_lens = batch["batch_size"], batch["d"], batch["seq_lens"]
        assert len(records) == B, f"{gf.name}: {len(records)} records for {B} datasets"
        if batch["X"].is_nested:  # seq_len_per_gp=True: nested tensor, one (T_b, H) tensor per dataset
            X = [x.to(torch.float32) for x in batch["X"].unbind()]
        else:
            X = sparse2dense(batch["X"], d.repeat_interleave(seq_lens[0]), dtype=torch.float32)
            X = X.view(B, seq_lens[0], -1)
        sizes.append(len(raw) / B)
        for b, rec in enumerate(records):
            errs = _check_record(rec, X[b], int(d[b]))
            n_ds += 1
            if errs:
                n_bad += 1
                print(f"{gf.name}[{b}]: " + "; ".join(errs[:3]))
            for f in rec["features"].values():
                if f["group"] == "x" and f["kept"] and f["cat_size"] <= 1:
                    num_unique.append(len(torch.unique(X[b][:, f["final_idx"]])))
    print(f"datasets checked: {n_ds}, with errors: {n_bad}")
    print(f"record size: mean {np.mean(sizes) / 1024:.1f} KB / dataset")
    if num_unique:
        print(f"numerical columns: median #unique = {np.median(num_unique):.0f} (should be large)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("determinism")
    p.add_argument("--n_batches", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_seq_len", type=int, default=512)
    p = sub.add_parser("validate")
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--max_batches", type=int, default=50)
    args = parser.parse_args()
    if args.cmd == "determinism":
        check_determinism(args.n_batches, args.batch_size, args.max_seq_len)
    else:
        validate_dir(args.dir, args.max_batches)
