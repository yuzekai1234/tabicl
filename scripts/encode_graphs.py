"""Encode the graph records of a prior dir into two-level SCM graphs (docs/delevopment/Encoding.md).

Reads every ``batch_XXXXXX_graphs.pkl`` written by ``python -m tabicl.prior --save_graphs True`` and writes
``batch_XXXXXX_enc.pkl`` (a list with one two-level encoding per dataset, see
``tabicl.prior.graph_lib._encoding.encode_graph_record``) to a separate dir, so that several encoding versions can
coexist next to one prior. Existing outputs are skipped, so an interrupted run can simply be restarted.

Usage (on the server):
    python scripts/encode_graphs.py run --src $DATA_ROOT/prior/clf_stage1_val_gp16_graphs --n_jobs 32
    python scripts/encode_graphs.py stats --dst $DATA_ROOT/graph_enc/v2/clf_stage1_val_gp16_graphs
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from tabicl.prior.graph_lib._encoding import (
    EDGE_TYPES,
    ENCODING_VERSION,
    ET_CONF,
    ET_PARENT,
    N_MECH,
    REL_TYPES,
    encode_graph_record,
)

DATA_ROOT = Path("/data/yzk/tableicl")


# ---- encoding


def _encode_file(job: tuple[Path, Path, str]) -> int:
    src, dst, confounder_agg = job
    records = pickle.loads(src.read_bytes())
    encs = [encode_graph_record(r, confounder_agg=confounder_agg) for r in records]
    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(encs, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(tmp, dst)  # atomic, so a killed run never leaves a truncated file behind
    return len(encs)


def run(src: Path, dst: Path | None, n_jobs: int, confounder_agg: str) -> None:
    dst = dst or DATA_ROOT / "graph_enc" / f"v{ENCODING_VERSION}" / src.name
    dst.mkdir(parents=True, exist_ok=True)
    meta = {"encoding_version": ENCODING_VERSION, "src": str(src), "confounder_agg": confounder_agg}
    meta_path = dst / "metadata.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        assert old == meta, f"{dst} was encoded with different settings: {old}"
    meta_path.write_text(json.dumps(meta, indent=2))

    jobs = []
    for gf in sorted(src.glob("batch_*_graphs.pkl")):
        out = dst / gf.name.replace("_graphs.pkl", "_enc.pkl")
        if not out.exists():
            jobs.append((gf, out, confounder_agg))
    print(f"{src} -> {dst}: {len(jobs)} batches to encode", flush=True)
    with Pool(n_jobs) as pool:
        for k, _ in enumerate(pool.imap_unordered(_encode_file, jobs, chunksize=4), 1):
            if k % 500 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}", flush=True)
    print("done")


# ---- statistics of an encoded dir


def stats(dst: Path, max_batches: int) -> None:
    files = sorted(dst.glob("batch_*_enc.pkl"))[:max_batches]
    assert files, f"no encoded batches in {dst}"
    n_cols, n_nodes, n_edges, sizes, rel = [], [], [], [], []
    usage = {r: [] for r in (ET_PARENT, ET_CONF)}
    for f in files:
        raw = f.read_bytes()
        encs = pickle.loads(raw)
        sizes.append(len(raw) / len(encs))
        for enc in encs:
            n_cols.append(len(enc["col_host"]))
            n_nodes.append(len(enc["host_node"]))
            n_edges.append(np.bincount(enc["edge_type"], minlength=len(EDGE_TYPES)))
            for r in usage:
                usage[r].extend(enc["edge_attr"][enc["edge_type"] == r, N_MECH].tolist())
            rel.extend(enc["pair_rel"][enc["pair_rel"] >= 0].tolist())
    n_edges = np.stack(n_edges)
    print(f"datasets: {len(n_cols)}, encoding size: {np.mean(sizes) / 1024:.1f} KB / dataset")
    print(f"columns (incl. Y): mean {np.mean(n_cols):.1f}; SCM nodes: mean {np.mean(n_nodes):.1f}, "
          f"max {np.max(n_nodes)}, single-node graphs {np.mean(np.array(n_nodes) == 1):.1%}")
    for r in usage:
        u = np.array(usage[r]) if usage[r] else np.zeros(1)
        print(f"  {EDGE_TYPES[r]:>3}: edges mean {n_edges[:, r].mean():5.1f}, max {n_edges[:, r].max():4d}, "
              f"usage mean {u.mean():.3f}, zero-usage {np.mean(u == 0):.1%}")
    rel_counts = np.bincount(rel, minlength=len(REL_TYPES)) / max(len(rel), 1)
    print("  pair relations: " + ", ".join(f"{n} {c:.1%}" for n, c in zip(REL_TYPES, rel_counts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--src", type=Path, required=True, help="prior dir containing batch_*_graphs.pkl")
    p.add_argument("--dst", type=Path, default=None, help="default: $DATA_ROOT/graph_enc/v<version>/<src name>")
    p.add_argument("--n_jobs", type=int, default=16)
    p.add_argument("--confounder_agg", choices=["max", "mean"], default="max")
    p = sub.add_parser("stats")
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--max_batches", type=int, default=20)
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.src, args.dst, args.n_jobs, args.confounder_agg)
    else:
        stats(args.dst, args.max_batches)
