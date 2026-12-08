"""Export the column SSL labels (docs/delevopment/col_ssl_tasks.csv) of a prior dir from its graph records.

Reads every ``batch_XXXXXX_graphs.pkl`` written by ``python -m tabicl.prior --save_graphs True`` and writes
``batch_XXXXXX.pt`` (named like the prior batch, so ``tabicl._colssl`` pairs them) to a separate dir: a list with one
dict of tensors per dataset, see ``tabicl.prior.graph_lib._col_graph.column_labels`` for the definitions and
``tabicl/_colssl/_data.py`` for the file contract. R2a / C1b (``strength``) need a generation-time estimate and are
not exported here. Existing outputs are skipped, so an interrupted run can simply be restarted.

``stats`` recomputes the labels of a few files and prints their distributions (hop distances to choose K, class
frequencies, direct links) and the same-node checks of the hop-0 class; ``--dep`` also reads the tables and reports
the |Spearman| of feature pairs per label group, a first check of whether the labels leave a trace in the data.

Usage (on the server):
    python scripts/export_col_ssl_labels.py run --src $DATA_ROOT/prior/clf_stage1_val_gp16_graphs --n_jobs 32
    python scripts/export_col_ssl_labels.py stats --src $DATA_ROOT/prior/clf_stage1_val_gp16_graphs --max_files 20
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from tabicl.prior.graph_lib._col_graph import (
    COL_LABELS_VERSION,
    CONVERTERS,
    FUNC_TYPES,
    HOP_DISCONNECTED,
    MERGE_TYPES,
    build_column_graph,
    column_labels,
    same_node_diagnostics,
    tabicl_columns,
)

DATA_ROOT = Path("/data/yzk/tableicl")
LABEL_ROOT = DATA_ROOT / "col_ssl_labels"
HOP_HIST_MAX = 10  # stats: distances above this are pooled


# ---- export


def _record_files(src: Path, max_files: int | None = None) -> List[Path]:
    files = sorted(src.glob("batch_*_graphs.pkl"))
    if not files:
        raise SystemExit(f"No graph records in {src} (generate the prior with --save_graphs True)")
    return files[:max_files] if max_files else files


def _to_tensors(labels: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in labels.items()}


def _export_file(job: tuple[Path, Path]) -> int:
    src, dst = job
    records = pickle.loads(src.read_bytes())
    rows = [_to_tensors(column_labels(r)) for r in records]
    tmp = dst.with_suffix(".tmp")
    torch.save(rows, tmp)
    os.replace(tmp, dst)  # atomic, so a killed run never leaves a truncated file behind
    return len(rows)


def run(args: argparse.Namespace) -> None:
    dst = args.dst or LABEL_ROOT / args.src.name
    dst.mkdir(parents=True, exist_ok=True)
    meta = {"col_labels_version": COL_LABELS_VERSION, "src": str(args.src), "hop_disconnected": HOP_DISCONNECTED}
    meta_path = dst / "metadata.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old != meta:
            raise SystemExit(f"{dst} holds labels made with other settings: {old}")
    meta_path.write_text(json.dumps(meta, indent=2))

    jobs = []
    for f in _record_files(args.src, args.max_files):
        out = dst / f.name.replace("_graphs.pkl", ".pt")
        if not out.exists():
            jobs.append((f, out))
    print(f"{len(jobs)} files to export to {dst}", flush=True)
    n = 0
    with Pool(args.n_jobs) as pool:
        for k, m in enumerate(pool.imap_unordered(_export_file, jobs, chunksize=1)):
            n += m
            if (k + 1) % 100 == 0 or k + 1 == len(jobs):
                print(f"  {k + 1}/{len(jobs)} files, {n} datasets", flush=True)


# ---- stats


DEP_GROUPS = ("same node, root", "same node, non-root", "hop 1", "hop 2", "hop >= 3", "disconnected")
DEP_MAX_ROWS = 512


def _abs_spearman(X: np.ndarray) -> np.ndarray:
    """|Spearman| between all columns of X (n, d); constant columns give 0."""
    ranks = X.argsort(axis=0).argsort(axis=0).astype(np.float64)
    ranks -= ranks.mean(axis=0)
    norm = np.linalg.norm(ranks, axis=0)
    norm[norm == 0] = np.inf
    ranks /= norm
    return np.abs(ranks.T @ ranks)


def _dep_group(hop: np.ndarray, same_root: np.ndarray) -> np.ndarray:
    """Index into ``DEP_GROUPS`` of every feature pair."""
    g = np.full(hop.shape, 4)
    g[hop == 1], g[hop == 2] = 2, 3
    g[hop == HOP_DISCONNECTED] = 5
    g[hop == 0] = np.where(same_root[hop == 0], 0, 1)
    return g


def _file_stats(path: Path, dep: bool = False) -> dict:
    """Counters of one record file; with ``dep`` also the |Spearman| of feature pairs per label group."""
    out = {
        "dep_n": Counter(),
        "dep_sum": Counter(),
        "dep_gt": Counter(),
        "datasets": 0,
        "d": [],
        "hop_feat": Counter(),
        "hop_y": Counter(),
        "merge": Counter(),
        "conv_feat": Counter(),
        "conv_y": Counter(),
        "func": Counter(),
        "feat_pairs": 0,
        "direct_feat": 0,
        "direct_y": 0,
        "same": Counter(),
    }
    batch = None
    if dep:
        from tabicl._colssl import load_prior_file

        batch = load_prior_file(path.with_name(path.name.replace("_graphs.pkl", ".pt")))
    for b, r in enumerate(pickle.loads(path.read_bytes())):
        g = build_column_graph(r)
        lab = column_labels(r, g)
        d = len(lab["conv"]) - 1
        if batch is not None and d > 1:
            n_train = min(int(batch["train_sizes"][b]), DEP_MAX_ROWS)
            rho = _abs_spearman(batch["X"][b, :n_train, :d].numpy())
            cols = tabicl_columns(r)
            root = np.array([not r["nodes"][g.vert_node[g.col_vertex[c]]]["parents"] for c in cols[:d]])
            iu_ = np.triu_indices(d, k=1)
            groups = _dep_group(lab["hop"][:d, :d][iu_].astype(np.int64), root[iu_[0]])
            r_pairs = rho[iu_]
            for k in range(len(DEP_GROUPS)):
                sel = r_pairs[groups == k]
                out["dep_n"][k] += len(sel)
                out["dep_sum"][k] += float(sel.sum())
                out["dep_gt"][k] += int((sel > 0.1).sum())
        out["datasets"] += 1
        out["d"].append(d)
        iu = np.triu_indices(d, k=1)
        hop_feat = lab["hop"][:d, :d][iu].astype(np.int64)
        hop_y = lab["hop"][:d, d].astype(np.int64)
        for name, h in (("hop_feat", hop_feat), ("hop_y", hop_y)):
            h = np.where(h == HOP_DISCONNECTED, -2, np.minimum(h, HOP_HIST_MAX + 1))
            out[name].update(h.tolist())
        out["merge"].update(lab["merge"][:d].tolist())
        out["conv_feat"].update(lab["conv"][:d].tolist())
        out["conv_y"].update([int(lab["conv"][d])])
        func_feat = lab["func"][:d, :d][iu]
        out["func"].update(func_feat[func_feat >= 0].tolist())
        out["feat_pairs"] += len(func_feat)
        out["direct_feat"] += int((func_feat >= 0).sum())
        out["direct_y"] += int((lab["func"][:d, d] >= 0).sum())
        out["same"].update(same_node_diagnostics(r, g))
    return out


def _merge_stats(parts: List[dict]) -> dict:
    total = parts[0]
    for p in parts[1:]:
        for k, v in p.items():
            total[k] = total[k] + v
    return total


def _hop_name(h: int) -> str:
    return "disconnected" if h == -2 else f">{HOP_HIST_MAX}" if h > HOP_HIST_MAX else str(h)


def _print_counter(title: str, c: Counter, names=None) -> dict:
    n = sum(c.values())
    print(f"\n{title} (n={n})")
    rows = {}
    keys = sorted(c, key=lambda k: (k == -2, k))  # "disconnected" (-2) last
    cum = 0.0
    for k in keys:
        share = c[k] / max(n, 1)
        cum += share
        label = names(k) if callable(names) else (names[k] if names is not None and k >= 0 else str(k))
        rows[label] = share
        print(f"  {label:20s} {c[k]:10d} {share:7.3f}  cum {cum:.3f}")
    return rows


def stats(args: argparse.Namespace) -> None:
    files = _record_files(args.src, args.max_files)
    with Pool(args.n_jobs) as pool:
        s = _merge_stats(pool.map(partial(_file_stats, dep=args.dep), files))
    print(f"{args.src}: {len(files)} files, {s['datasets']} datasets, mean d {np.mean(s['d']):.1f}")
    report = {
        "R1 hop (feature pairs)": _print_counter("R1 hop distance, feature pairs", s["hop_feat"], _hop_name),
        "C1 hop (column to Y)": _print_counter("C1 hop distance, column to Y", s["hop_y"], _hop_name),
        "C2 merge": _print_counter("C2 merge type (-1 = root)", s["merge"], MERGE_TYPES),
        "C4 conv": _print_counter("C4 converter", s["conv_feat"], CONVERTERS),
        "Y1 conv": _print_counter("Y1 converter", s["conv_y"], CONVERTERS),
        "R2b func": _print_counter("R2b function type on direct links", s["func"], FUNC_TYPES),
    }
    same = s["same"]
    print(f"\ndirect links: {s['direct_feat']} of {s['feat_pairs']} feature pairs "
          f"({s['direct_feat'] / max(s['feat_pairs'], 1):.3f}), {s['direct_y']} column-Y pairs "
          f"({s['direct_y'] / max(sum(s['d']), 1):.3f} of columns)")
    print(f"same-node pairs: {same['pairs']} ({same['pairs'] / max(s['feat_pairs'] + sum(s['d']), 1):.3f} of pairs), "
          f"at root nodes {same['root'] / max(same['pairs'], 1):.3f}, "
          f"downstream readers differ {same['child_diff'] / max(same['pairs'], 1):.3f}, "
          f"both isolated {same['isolated'] / max(same['pairs'], 1):.3f}")
    if args.dep:
        # if a label group looks like the disconnected pairs here, the table can hardly reveal it (at least through
        # monotone dependence; Spearman misses non-monotone links)
        print(f"\n|Spearman| of feature pairs on <= {DEP_MAX_ROWS} training rows, by label group")
        report["dependence"] = {}
        for k, name in enumerate(DEP_GROUPS):
            n = s["dep_n"][k]
            mean, gt = s["dep_sum"][k] / max(n, 1), s["dep_gt"][k] / max(n, 1)
            report["dependence"][name] = {"n": n, "mean_abs_spearman": mean, "share_gt_0.1": gt}
            print(f"  {name:22s} n={n:9d}  mean {mean:.3f}  share > 0.1 {gt:.3f}")
    if args.out:
        report |= {"files": len(files), "datasets": s["datasets"], "same_node": dict(same),
                   "direct_feat": s["direct_feat"], "feat_pairs": s["feat_pairs"], "direct_y": s["direct_y"]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))
        print(f"wrote {args.out}")


# ---- cli


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="write the label files")
    p.add_argument("--src", type=Path, required=True, help="Prior dir with batch_XXXXXX_graphs.pkl")
    p.add_argument("--dst", type=Path, default=None, help="Default: col_ssl_labels/<src name>")
    p.add_argument("--max_files", type=int, default=None)
    p.add_argument("--n_jobs", type=int, default=32)
    p.set_defaults(func=run)

    p = sub.add_parser("stats", help="label distributions and same-node checks")
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--max_files", type=int, default=20)
    p.add_argument("--n_jobs", type=int, default=20)
    p.add_argument("--out", type=Path, default=None, help="Write the distributions as JSON")
    p.add_argument("--dep", action="store_true", help="Also measure |Spearman| of feature pairs per label group")
    p.set_defaults(func=stats)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
