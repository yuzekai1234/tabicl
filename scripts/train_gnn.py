"""Self-supervised pretraining of the SCM-level GNN and export of its node representations.

The GNN is trained on encoded graphs (``scripts/encode_graphs.py``, encoding v2). Generalization is not a goal of the
pilot, so any split may be used for training; the val split is only used to watch the SSL metrics.

Usage (on the server):
    # train on the first 1000 batch files (64k graphs) of the train split
    python scripts/train_gnn.py train --name gnn_v1 --max_train_files 1000 --epochs 5 --device cuda:0

    # write the SCM node (and node pair) representations of every graph
    python scripts/train_gnn.py export --ckpt $DATA_ROOT/checkpoints/gnn/gnn_v1/last.ckpt \
        --src $DATA_ROOT/graph_enc/v6/clf_stage1_val_gp16_graphs --pair_repr

Exported files ``gnn_emb/<run>/<prior dir>/batch_XXXXXX.pt`` hold, per dataset, ``node_h`` (H, d) fp16 together
with ``col_host`` and ``col_x``, so that a column representation is ``z_i = node_h[col_host[i]] + MLP_col(col_x[i])``.
With ``--pair_repr`` they also hold ``pair_z`` (H, H, d) fp16, the symmetric pair representation the SSL pair heads
read (decoded by the source-conditioned NBF decoder if the run has one): the relation of columns i and j is
``pair_z[col_host[i], col_host[j]]``. The diagonal (a node with itself) was never trained and should not be used;
two columns on the same node need their own "same node" representation.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tabicl._gnn import EncodedGraphFiles, GraphSSL, collate_graphs
from tabicl._gnn._ssl import identifiable_col_x, inferable_col_x
from tabicl.prior.graph_lib._encoding import ENCODING_VERSION

DATA_ROOT = Path("/data/yzk/tableicl")
ENC_ROOT = DATA_ROOT / "graph_enc" / f"v{ENCODING_VERSION}"
DEFAULT_TRAIN = ENC_ROOT / "clf_stage1_10k_gp16_graphs"
DEFAULT_VAL = ENC_ROOT / "clf_stage1_val_gp16_graphs"


# ---- helpers


def _to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _mean_metrics(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}


@torch.no_grad()
def _evaluate(model: GraphSSL, loader: DataLoader, device: torch.device, amp: bool = False) -> dict:
    model.eval()
    # fixed corruption so that evaluations at different steps are comparable
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(0)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            rows = [model(_to_device(b, device))[1] for b in loader]
    model.train()
    return _mean_metrics(rows)


def _lr_at(step: int, total: int, warmup: int, lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    return lr * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


# ---- train


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    ckpt_dir = args.ckpt_dir or DATA_ROOT / "checkpoints" / "gnn" / args.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_set = EncodedGraphFiles(args.train_dirs, max_files=args.max_train_files)
    val_set = EncodedGraphFiles([args.val_dir])
    loader_kw = dict(collate_fn=collate_graphs, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(
        train_set, batch_size=args.files_per_batch, shuffle=True, drop_last=True, persistent_workers=True, **loader_kw
    )
    val_loader = DataLoader(val_set, batch_size=args.files_per_batch, **loader_kw)

    model = GraphSSL(
        d=args.d,
        n_layers=args.n_layers,
        p_edge=args.p_edge,
        edge_mode=args.edge_mode,
        nbf_layers=args.nbf_layers,
        clean_view=args.clean_view,
        loss_weights=tuple(args.loss_weights),
        hard_negatives=args.hard_negatives,
        link_mlp=args.link_mlp,
        p_edge_jitter=args.p_edge_jitter,
        link_refine=args.link_refine,
        link_residual=args.link_residual,
        transe_layers=args.transe_layers,
        identifiable=args.identifiable,
        inferable=args.inferable,
    ).to(device)
    opt =torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * len(train_loader)
    print(f"{len(train_set)} train files ({len(train_set) * 64} graphs), {total} steps, "
          f"{sum(p.numel() for p in model.parameters()) / 1e3:.0f}k parameters", flush=True)

    run = None
    if args.swanlab_project:
        import swanlab

        run = swanlab.init(project=args.swanlab_project, experiment_name=args.name, config=vars(args))

    step, rows, t0 = 0, [], time.time()
    for epoch in range(args.epochs):
        for batch in train_loader:
            for g in opt.param_groups:
                g["lr"] = _lr_at(step, total, args.warmup, args.lr)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
                loss, metrics = model(_to_device(batch, device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            rows.append(metrics)
            step += 1

            if step % args.log_every == 0:
                m = _mean_metrics(rows)
                rows = []
                print(f"step {step}/{total} ep {epoch} loss {m['loss']:.3f} (node {m['loss_node']:.3f}, "
                      f"pair {m['loss_pair']:.3f}) rel_bacc {m['pair/rel_balanced_acc']:.3f} "
                      f"{(time.time() - t0) / args.log_every * 1000:.0f} ms/step", flush=True)
                t0 = time.time()
                if run is not None:
                    swanlab.log({f"train/{k}": v for k, v in m.items()} | {"train/lr": opt.param_groups[0]["lr"]},
                                step=step)
            if step % args.eval_every == 0 or step == total:
                m = _evaluate(model, val_loader, device, args.amp)
                print("  val " + " ".join(f"{k}={v:.3f}" for k, v in m.items()), flush=True)
                if run is not None:
                    swanlab.log({f"val/{k}": v for k, v in m.items()}, step=step)
                torch.save({"model": model.state_dict(), "args": vars(args), "step": step}, ckpt_dir / "last.ckpt")
    print(f"saved {ckpt_dir / 'last.ckpt'}")


# ---- export


@torch.no_grad()
def export(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = ckpt["args"]
    model = GraphSSL(
        d=targs["d"],
        n_layers=targs["n_layers"],
        edge_mode=targs.get("edge_mode", "typed"),
        nbf_layers=targs.get("nbf_layers", 0),
        link_mlp=targs.get("link_mlp", False),
        link_refine=targs.get("link_refine", 0),
        link_residual=targs.get("link_residual", False),
        transe_layers=targs.get("transe_layers", 0),
        identifiable=targs.get("identifiable", False),
        inferable=targs.get("inferable", False),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    # the injector adds MLP_col(col_x) to every column, so a reduced-view run must not export the full column vectors;
    # the inferable view exports its own 9-dim layout (inject with --graph_col_dim 9)
    col_fn = identifiable_col_x if model.identifiable else inferable_col_x if model.inferable else (lambda x: x)

    if args.pair_repr and model.nbf_layers is None:
        print("warning: the run has no NBF decoder, pair_z is built from the two node vectors only", flush=True)

    dst = args.dst or DATA_ROOT / "gnn_emb" / targs["name"] / args.src.name
    dst.mkdir(parents=True, exist_ok=True)
    # finished files are skipped on a rerun, so they must already hold what this run would write
    done = sorted(dst.glob("batch_*.pt"))
    if done and args.pair_repr and "pair_z" not in torch.load(done[0], weights_only=False)[0]:
        raise SystemExit(f"{dst} was exported without --pair_repr; export to a new --dst")
    files = EncodedGraphFiles([args.src])
    for k, f in enumerate(files.files):
        out = dst / f.name.replace("_enc.pkl", ".pt")
        if out.exists():
            continue
        encs = files[k]
        batch = _to_device(collate_graphs([encs]), device)
        h = model.embed(batch).cpu()
        z = model.pair_repr_full(batch).cpu() if args.pair_repr else None
        rows = []
        for b, e in enumerate(encs):
            n = len(e["host_node"])
            row = {
                "node_h": h[b, :n].half(),
                "col_host": torch.from_numpy(e["col_host"].astype(np.int64)),
                "col_x": col_fn(torch.from_numpy(e["col_x"])),
            }
            if z is not None:
                row["pair_z"] = z[b, :n, :n].half()
            rows.append(row)
        tmp = out.with_suffix(".tmp")
        torch.save(rows, tmp)
        tmp.replace(out)
        if (k + 1) % 1000 == 0:
            print(f"  {k + 1}/{len(files)}", flush=True)
    print(f"exported {len(files)} files to {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("train")
    p.add_argument("--name", required=True, help="run name, also the checkpoint / export dir name")
    p.add_argument("--train_dirs", type=Path, nargs="+", default=[DEFAULT_TRAIN])
    p.add_argument("--val_dir", type=Path, default=DEFAULT_VAL)
    p.add_argument("--max_train_files", type=int, default=1000, help="batch files per train dir (64 graphs each)")
    p.add_argument("--files_per_batch", type=int, default=4, help="batch files per step (4 -> 256 graphs)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--p_edge", type=float, default=0.25)
    p.add_argument("--nbf_layers", type=int, default=0, help="layers of the source-conditioned pair decoder, 0 = off")
    p.add_argument("--edge_mode", choices=["typed", "symmetric"], default="symmetric",
                   help="symmetric: one edge pair per connected node pair, direction only in the features; "
                   "typed: ->, <-, <-> edge types")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--ckpt_dir", type=Path, default=None, help="default: $DATA_ROOT/checkpoints/gnn/<name>")
    p.add_argument("--swanlab_project", default=None, help="log to this swanlab project (off by default)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--clean_view", action="store_true", help="learn full-graph targets on the uncorrupted graph")
    p.add_argument("--loss_weights", type=float, nargs=3, default=[1.0, 1.0, 1.0],
                   help="weights of the node, pair and dropped-edge losses")
    p.add_argument("--hard_negatives", action="store_true", help="negatives of the dropped-edge task matched near / far")
    p.add_argument("--link_mlp", action="store_true", help="MLP head for the dropped-edge task")
    p.add_argument("--p_edge_jitter", type=float, default=0.0, help="per-graph p_edge drawn from p_edge +- jitter")
    p.add_argument("--link_refine", type=int, default=0,
                   help="rounds of dropped-edge refinement from the edge mass the two ends get elsewhere")
    p.add_argument("--transe_layers", type=int, default=0,
                   help="separate TransE-style edge module with its own encoder of this many layers (0: off)")
    p.add_argument("--link_residual", action="store_true",
                   help="feed the dropped-edge head the direct parents / children (count, widths) each node misses")
    p.add_argument("--amp",action="store_true", help="bf16 autocast (the NBF decoder holds one graph copy per source)")
    p.add_argument("--identifiable", action="store_true",
                   help="ablation X-4: only table-identifiable inputs / targets (skeleton, is-Y, column counts; "
                   "dependence and skeleton distance); the export then also trims col_x")
    p.add_argument("--inferable", action="store_true",
                   help="ablation X-5: identifiable plus statistically inferable information (node mechanisms, "
                   "direction, causal vs. confounding) with its own input layout; the export writes 9-dim col_x")
    p = sub.add_parser("export")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True, help="encoded dir (graph_enc/v<version>/<prior dir>)")
    p.add_argument("--dst", type=Path, default=None, help="default: $DATA_ROOT/gnn_emb/<run name>/<prior dir>")
    p.add_argument("--pair_repr", action="store_true",
                   help="also export the symmetric pair representation of every node pair (pair_z, H x H x d)")
    p.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    train(args) if args.cmd == "train" else export(args)
