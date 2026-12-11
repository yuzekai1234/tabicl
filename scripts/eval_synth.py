"""Evaluate TabICL classifier checkpoints on the synthetic val / test priors (graph injection experiment).

Real benchmarks have no SCM, so models with graph injection (docs/delevopment/Inject.md) are compared on held-out
batches of the stage 1 prior, with the GNN representations exported for the same batches. Every dataset is
evaluated exactly as in training (training forward under no_grad, no ensembling, CE over all max_classes logits),
which also sidesteps feature shuffling. Results are appended per batch file to a CSV, so a run can be resumed.
Models with column-SSL injection (``--colssl_ckpt``) carry their frozen column encoder. SCM truth models use
label sidecars from the selected prior split.

Usage (on the server):
  python scripts/eval_synth.py run --split val --name base_s2000 \
      --ckpt /data/yzk/tableicl/checkpoints/tabiclv2-clf/inject/stage1_base_s2000/step-2000.ckpt --device cuda:0
  python scripts/eval_synth.py run --split val --name inject_s2000 --ckpt .../stage1_inject_s2000/step-2000.ckpt
  python scripts/eval_synth.py summary --split val --ref base_s2000
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from tabicl._colssl import build_truth_batch
from tabicl._model.tabicl import TabICL
from tabicl.prior._genload import LoadPriorDataset
from tabicl.train._graph_batch import build_graph_batch

DATA_ROOT = Path("/data/yzk/tableicl")
PRIOR_DIRS = {
    "val": DATA_ROOT / "prior" / "clf_stage1_val_gp16_graphs",
    "test": DATA_ROOT / "prior" / "clf_stage1_test_gp16_graphs",
    "value_val": DATA_ROOT / "prior" / "clf_stage1_value_val_gp16",
    "value_test": DATA_ROOT / "prior" / "clf_stage1_value_test_gp16",
}
GNN_RUN = "gnn_r9_res_ep10"
RESULTS = "/data/yzk/tabicl/results/eval_synth"


# ----------------------------------------------------------------------------- run
def _load_model(ckpt_path: str, device: str) -> tuple[TabICL, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    model = TabICL(**config)
    model.load_state_dict(ckpt["state_dict"])
    if config.get("dropout", 0.0) > 0:
        raise ValueError("the training forward is used for evaluation, which needs dropout = 0")
    # training forward (graph injection is not supported by the inference path); no_grad below
    return model.to(device).train(), config


@torch.no_grad()
def cmd_run(args: argparse.Namespace) -> None:
    torch.manual_seed(0)  # fixed permutation for --shuffle
    model, config = _load_model(args.ckpt, args.device)
    use_graph = model.uses_graph
    use_colssl = model.col_encoder is not None  # column-SSL injection: computed on the fly, needs no graph_dir
    truth_config = model.colssl_truth
    model.colssl_shuffle = (use_colssl or truth_config is not None) and args.shuffle
    prior_dir = PRIOR_DIRS[args.split]
    graph_dir = args.graph_dir or DATA_ROOT / "gnn_emb" / GNN_RUN / prior_dir.name
    label_dir = args.colssl_label_dir or DATA_ROOT / "col_ssl_labels" / prior_dir.name
    # Value priors also contain batch_XXXXXX_value.pt.
    n_files = sum(path.stem[6:].isdigit() for path in prior_dir.glob("batch_*.pt"))
    if n_files == 0:
        raise FileNotFoundError(f"No prior batches found in {prior_dir}.")
    if args.max_files is not None:
        n_files = min(n_files, args.max_files)
    loader = LoadPriorDataset(
        prior_dir,
        batch_size=64,
        max_batches=n_files,
        timeout=0,
        graph_dir=graph_dir if use_graph else None,
        colssl_label_dir=label_dir if truth_config is not None else None,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    out = f"{args.out_dir}/{args.split}__{args.name}.csv"
    done = set(pd.read_csv(out)["file"]) if os.path.exists(out) else set()
    print(
        f"{args.name}: {n_files} files of {prior_dir.name}, graph={use_graph}, colssl={use_colssl}, "
        f"truth={truth_config is not None}, {len(done)} done",
        flush=True,
    )

    for f in range(n_files):
        batch = next(loader)
        if f in done:
            continue
        X, y, d, seq_lens, train_sizes = [t.to_padded_tensor(padding=0.0) if t.is_nested else t for t in batch[:5]]
        rows = []
        for s in range(0, len(d), args.micro):
            sl = slice(s, s + args.micro)
            if len(seq_lens[sl].unique()) > 1 or len(train_sizes[sl].unique()) > 1:
                raise ValueError("a micro batch must lie inside one group; use a divisor of batch_size_per_gp")
            seq_len, train_size = int(seq_lens[s]), int(train_sizes[s])
            mx = X[sl, :seq_len, : int(d[sl].max())].to(args.device)
            my = y[sl, :seq_len].to(args.device)
            kwargs = {}
            if use_graph:
                kwargs["graph"] = build_graph_batch(
                    batch[5][sl],
                    d[sl],
                    n_cols=mx.shape[-1],
                    with_pairs=config.get("graph_inject_rel", False),
                    shuffle=args.shuffle,
                    device=args.device,
                )
            if use_colssl:
                kwargs["col_d"] = d[sl].to(args.device)
            if truth_config is not None:
                kwargs["truth"] = build_truth_batch(
                    batch[5][sl], d[sl], mx.shape[-1], truth_config["tasks"], device=args.device
                )
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                logits = model(mx, my[:, :train_size], None, **kwargs).float()  # (B, test_size, max_classes)
            y_test = my[:, train_size:].long()
            ce = F.cross_entropy(logits.transpose(1, 2), y_test, reduction="none").mean(1)
            acc = (logits.argmax(-1) == y_test).float().mean(1)
            for b in range(len(ce)):
                rows.append(
                    {
                        "file": f,
                        "idx": s + b,
                        "d": int(d[s + b]),
                        "n_classes": int(my[b].max()) + 1,
                        "train_size": train_size,
                        "test_size": seq_len - train_size,
                        "ce": ce[b].item(),
                        "acc": acc[b].item(),
                    }
                )
        pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        if (f + 1) % 10 == 0:
            print(f"  {f + 1}/{n_files}", flush=True)
    res = pd.read_csv(out)
    print(f"{args.name}: {len(res)} datasets, ce {res.ce.mean():.4f}, acc {res.acc.mean():.4f}")


# ----------------------------------------------------------------------------- summary
def cmd_summary(args: argparse.Namespace) -> None:
    prefix = f"{args.split}__"
    files = sorted(f for f in os.listdir(args.out_dir) if f.startswith(prefix) and f.endswith(".csv"))
    res = {f[len(prefix) : -4]: pd.read_csv(f"{args.out_dir}/{f}").set_index(["file", "idx"]) for f in files}
    if not res:
        raise SystemExit(f"no results for split {args.split} in {args.out_dir}")
    common = sorted(set.intersection(*(set(r.index) for r in res.values())))
    rows = []
    for name, r in res.items():
        r = r.loc[common]
        row = {"model": name, "n": len(r), "ce": r.ce.mean(), "acc": r.acc.mean()}
        if args.ref in res:
            ref = res[args.ref].loc[common]
            row["d_ce"] = (r.ce - ref.ce).mean()
            row["d_acc"] = (r.acc - ref.acc).mean()
            row["ce_better"] = (r.ce < ref.ce).mean()  # share of datasets with lower CE than the reference
        rows.append(row)
    print(pd.DataFrame(rows).sort_values("ce").to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--split", choices=list(PRIOR_DIRS), default="val")
    r.add_argument("--name", required=True)
    r.add_argument("--ckpt", required=True)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--micro", type=int, default=16, help="datasets per forward; must divide batch_size_per_gp")
    r.add_argument("--graph_dir", type=Path, default=None, help=f"default: gnn_emb/{GNN_RUN}/<prior dir>")
    r.add_argument("--colssl_label_dir", type=Path, default=None, help="default: col_ssl_labels/<prior dir>")
    r.add_argument("--shuffle", action="store_true", help="permute the injected information across columns")
    r.add_argument("--max_files", type=int, default=None, help="only the first batch files (smoke tests)")
    r.add_argument("--amp", type=lambda s: s.lower() == "true", default=True, help="bf16 autocast (as in training)")
    r.add_argument("--out_dir", default=RESULTS)
    s = sub.add_parser("summary")
    s.add_argument("--split", choices=list(PRIOR_DIRS), default="val")
    s.add_argument("--ref", default=None, help="model to compare against (paired per dataset)")
    s.add_argument("--out_dir", default=RESULTS)
    args = p.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    main()
