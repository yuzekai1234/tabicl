"""Oracle feature selection for TabICL (docs/delevopment/scm_info_exploration.csv, rows B-1 / B-2).

Does TabICL lose accuracy because of columns it should ignore? A trained checkpoint is evaluated, without any
training, on the same datasets with the columns restricted by the true SCM:

- ``all``      every column (reference);
- ``related``  (B-1) columns whose SCM node shares an ancestor with Y's node (itself included), i.e. columns that are
               not marginally independent of Y in the graph;
- ``mb``       (B-2) columns on the nodes of Y's Markov boundary in the latent projection (ADMG) over observed
               nodes (hosting a kept column, or Y): for w in {Y} and Y's children, the district of w and the parents
               of that district, plus the other columns on Y's own node;
- ``rand_related`` / ``rand_mb``  as many random columns as ``related`` / ``mb`` keep (control: fewer columns alone).

Observed nodes are only partially observed (a column is one slice of a node's matrix, categorical columns are
discretized), so ``mb`` is the structural Markov boundary with observed nodes treated as fully observed; the true
boundary over columns is larger. Neither set uses causal direction as a feature; direction is only used to compute
the sets, which are identifiable (independence / Markov boundary).

Kept columns are moved to the front and the rest is zero-padded, as for datasets with fewer features in training
(the v2 model ignores ``d``). Results are paired per dataset.

Usage (on the server):
  python scripts/oracle_feature_select.py run --split test --name v2_base_s13000 --ckpt $CKPT --device cuda:0
  python scripts/oracle_feature_select.py run --split oracle --name base_s10000 --ckpt $CKPT --device cuda:1
  python scripts/oracle_feature_select.py summary
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_headroom import EVAL_SYNTH, ORACLE_DIR, RESULTS, TEST_DIR, _ancestors, _bins  # noqa: E402

SPLITS = {"test": TEST_DIR, "oracle": ORACLE_DIR}
ORACLE_FILES = 16  # the oracle val set was fitted on its first 16 batches (row 0-1)
VARIANTS = ["all", "related", "mb", "rand_related", "rand_mb"]
OUT = RESULTS / "feature_select"


# ---- column sets from the graph record


def _districts(nodes: List[int], bi: Dict[int, set]) -> Dict[int, set]:
    """Connected components of the bidirected part of the latent projection."""
    dis: Dict[int, set] = {}
    for v in nodes:
        if v in dis:
            continue
        comp, stack = set(), [v]
        while stack:
            a = stack.pop()
            if a not in comp:
                comp.add(a)
                stack.extend(bi[a] - comp)
        for a in comp:
            dis[a] = comp
    return dis


def column_sets(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Saved column indices (``final_idx``) of the ``related`` and ``mb`` sets of one dataset."""
    nodes = rec["nodes"]
    parents = [list(n["parents"]) for n in nodes]
    feats = rec["features"]
    y_node = next(v["node"] for v in feats.values() if v["group"] == "y")
    cols_of: Dict[int, List[int]] = {}
    for v in feats.values():
        if v["group"] == "x" and v.get("kept", False):
            cols_of.setdefault(v["node"], []).append(int(v["final_idx"]))
    observed = set(cols_of) | {y_node}

    # B-1: shares an ancestor (itself included) with Y's node
    anc_y = _ancestors(parents, y_node) | {y_node}
    related_nodes = {a for a in cols_of if (_ancestors(parents, a) | {a}) & anc_y}

    # B-2: latent projection over observed nodes. a -> b if a directed path a -> ... -> b has only latent intermediate
    # nodes; a <-> b if a latent node reaches both through latent-only paths.
    proj_pa: Dict[int, set] = {}
    lat_anc: Dict[int, set] = {}
    for b in observed:
        pa, lat, stack, seen = set(), set(), list(parents[b]), set()
        while stack:
            a = stack.pop()
            if a in seen:
                continue
            seen.add(a)
            if a in observed:
                pa.add(a)
            else:
                lat.add(a)
                stack.extend(parents[a])
        proj_pa[b], lat_anc[b] = pa, lat
    bi = {a: {b for b in observed if b != a and lat_anc[a] & lat_anc[b]} for a in observed}
    dis = _districts(sorted(observed), bi)
    children = {b for b in observed if y_node in proj_pa[b]}
    mb_nodes = set()
    for w in {y_node} | children:
        mb_nodes |= dis[w]
        for u in dis[w]:
            mb_nodes |= proj_pa[u]

    def cols(group: set) -> List[int]:
        return sorted(c for a in group for c in cols_of.get(a, []))

    return {
        "related": cols(related_nodes),
        "mb": cols(mb_nodes),  # includes the other columns on Y's own node
        "d": sum(len(c) for c in cols_of.values()),
    }


# ---- run


def _load_model(ckpt_path: str, device: str):
    from tabicl._model.tabicl import TabICL

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = TabICL(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    assert ckpt["config"].get("dropout", 0.0) == 0, "the training forward is used for evaluation, needs dropout = 0"
    return model.to(device).train()


@torch.no_grad()
def cmd_run(args: argparse.Namespace) -> None:
    model = _load_model(args.ckpt, args.device)
    prior_dir = SPLITS[args.split]
    files = sorted(prior_dir.glob("batch_??????.pt"))
    if args.split == "oracle":
        files = files[:ORACLE_FILES]
    if args.max_files is not None:
        files = files[: args.max_files]
    rng = np.random.default_rng(0)  # same random controls for every checkpoint
    rows = []
    for path in files:
        f = int(path.stem.split("_")[1])
        batch = torch.load(path, map_location="cpu", weights_only=True)
        records = pickle.loads((prior_dir / f"batch_{f:06d}_graphs.pkl").read_bytes())
        X_all, y_all = batch["X"].unbind(), batch["y"].unbind()  # nested tensors (seq_len_per_gp)
        d, seq_lens, train_sizes = batch["d"], batch["seq_lens"], batch["train_sizes"]
        sets = []
        for i, rec in enumerate(records):
            s = column_sets(rec)
            assert s["d"] == int(d[i]), f"file {f} dataset {i}: record has {s['d']} kept columns, batch has {d[i]}"
            n = int(d[i])
            s["all"] = list(range(n))
            s["rand_related"] = sorted(rng.choice(n, len(s["related"]), replace=False).tolist())
            s["rand_mb"] = sorted(rng.choice(n, len(s["mb"]), replace=False).tolist())
            sets.append(s)
        for s0 in range(0, len(d), args.micro):
            idx = list(range(s0, min(s0 + args.micro, len(d))))
            assert len(seq_lens[idx].unique()) == 1 and len(train_sizes[idx].unique()) == 1, "micro crosses groups"
            T, ts = int(seq_lens[s0]), int(train_sizes[s0])
            my = torch.stack([y_all[i] for i in idx]).to(args.device)
            y_te = my[:, ts:].long()
            for var in VARIANTS:
                H = max(1, max(len(sets[i][var]) for i in idx))
                mx = torch.zeros(len(idx), T, H)
                for b, i in enumerate(idx):
                    c = sets[i][var]
                    if c:
                        mx[b, :, : len(c)] = X_all[i][:, c]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                    # d=None as in training (v2 default --ignore_d True)
                    logits = model(mx.to(args.device), my[:, :ts], None).float()
                ce = F.cross_entropy(logits.transpose(1, 2), y_te, reduction="none").mean(1)
                acc = (logits.argmax(-1) == y_te).float().mean(1)
                for b, i in enumerate(idx):
                    rows.append(
                        {
                            "file": f,
                            "idx": i,
                            "variant": var,
                            "d": sets[i]["d"],
                            "n_cols": len(sets[i][var]),
                            "ce": ce[b].item(),
                            "acc": acc[b].item(),
                        }
                    )
        print(f"{args.name} {args.split}: file {f} done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{args.split}__{args.name}.csv"
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    print(res.groupby("variant")[["n_cols", "ce", "acc"]].mean().to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"-> {out}")


# ---- summary


def _wide(path: Path) -> pd.DataFrame:
    r = pd.read_csv(path)
    w = r.pivot_table(index=["file", "idx"], columns="variant", values=["ce", "acc", "n_cols"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w["d"] = r.groupby(["file", "idx"])["d"].first()
    return w.reset_index()


def cmd_summary(args: argparse.Namespace) -> None:
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    lines: List[str] = []

    def show(title: str, t: pd.DataFrame, name: str) -> None:
        text = f"\n## {title}\n{t.to_string(float_format=fmt)}"
        print(text)
        lines.append(text)
        t.to_csv(OUT / f"summary_{name}.csv")

    for path in sorted(p for s in SPLITS for p in OUT.glob(f"{s}__*.csv")):  # not the summary_* files
        split, name = path.stem.split("__", 1)
        w = _wide(path)
        w["frac_related"] = w.n_cols_related / w.d
        w["frac_mb"] = w.n_cols_mb / w.d
        overall = {}
        for v in VARIANTS:
            delta = w[f"ce_{v}"] - w.ce_all
            overall[v] = {
                "n_cols": w[f"n_cols_{v}"].mean(),
                "ce": w[f"ce_{v}"].mean(),
                "acc": w[f"acc_{v}"].mean(),
                "d_ce": delta.mean(),
                "d_ce_se": delta.std() / np.sqrt(len(w)),
                "rel_d_ce": delta.mean() / w.ce_all.mean(),
                "share_better": (delta < 0).mean(),
            }
        show(f"{split} / {name}: {len(w)} datasets, CE change vs all columns", pd.DataFrame(overall).T, f"{split}__{name}")

        cols = {v: f"ce_{v}" for v in VARIANTS}
        strata = {
            "d": _bins(w.d, [1, 11, 21, 41, 71, 101]),
            "frac_related": _bins(w.frac_related, [0, 0.5, 0.8, 0.99, 1.01], "{:.2f}"),
            "frac_mb": _bins(w.frac_mb, [0, 0.25, 0.5, 0.75, 0.99, 1.01], "{:.2f}"),
        }
        for sname, by in strata.items():
            g = w.groupby(by, observed=True)
            t = pd.DataFrame({"n": g.size(), **{k: g[c].mean() for k, c in cols.items()}})
            for v in VARIANTS[1:]:
                t[f"rel_{v}"] = (t[v] - t["all"]) / t["all"]
            show(f"{split} / {name}: CE by {sname}", t, f"{split}__{name}__by_{sname}")

        if split == "test" and (EVAL_SYNTH / "test__v2_base_s3000.csv").exists():
            # compare with the injection gains on the same datasets (both relative to v2_base_s3000)
            base = pd.read_csv(EVAL_SYNTH / "test__v2_base_s3000.csv")[["file", "idx", "ce"]].rename(columns={"ce": "b"})
            m = w.merge(base, on=["file", "idx"])
            corr = {}
            for k, fname in {"labels": "test__v2_labels_inject_s3000.csv", "gnn": "test__v2_inject_s3000.csv"}.items():
                r = pd.read_csv(EVAL_SYNTH / fname)[["file", "idx", "ce"]].rename(columns={"ce": k})
                m = m.merge(r, on=["file", "idx"])
                gain = m[k] - m.b
                corr[k] = {
                    "inject gain": gain.mean(),
                    "rel inject gain": gain.mean() / m.b.mean(),
                    "spearman(gain, related - all)": gain.corr(m.ce_related - m.ce_all, method="spearman"),
                    "spearman(gain, mb - all)": gain.corr(m.ce_mb - m.ce_all, method="spearman"),
                    "eval of base ckpt here (sanity) vs eval_synth": m.ce_all.mean() - m.b.mean(),
                }
            show(f"{split} / {name}: relation to the injection gains", pd.DataFrame(corr), f"{split}__{name}__inject")

        if split == "oracle" and (RESULTS / "merged_oracle.csv").exists():
            o = pd.read_csv(RESULTS / "merged_oracle.csv")[["file", "idx", "ce_oracle"]]
            m = w.merge(o, on=["file", "idx"])
            gap = (m.ce_all - m.ce_oracle).mean()
            closed = {v: {"gap closed": (m.ce_all - m[f"ce_{v}"]).mean(), "share of oracle gap": (m.ce_all - m[f"ce_{v}"]).mean() / gap}
                      for v in VARIANTS[1:]}  # fmt: skip
            show(f"{split} / {name}: share of the 0-1 oracle gap ({gap:.4f}) closed", pd.DataFrame(closed).T,
                 f"{split}__{name}__oracle_gap")  # fmt: skip
    (OUT / "summary.txt").write_text("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--split", choices=list(SPLITS), default="test")
    r.add_argument("--name", required=True)
    r.add_argument("--ckpt", required=True)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--micro", type=int, default=16, help="datasets per forward; must divide batch_size_per_gp")
    r.add_argument("--max_files", type=int, default=None)
    r.add_argument("--amp", type=lambda v: v.lower() == "true", default=True)
    sub.add_parser("summary")
    args = p.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    main()
