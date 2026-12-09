"""Self-supervised training of the TabICL-based column encoder (``tabicl._colssl``, docs/delevopment/col_ssl_tasks.csv).

The encoder reads only the training rows of every prior table and predicts the SCM-derived column / column-pair
labels written next to the prior (label format: ``tabicl/_colssl/_data.py``). TF_col and TF_row start from a TabICL
checkpoint (``--init_ckpt``, ``none`` for random init) and train at ``--backbone_lr``; the new modules (Y token,
column-set transformer, pair readout, heads) train at ``--lr``. Augmentation: random training-row subsets per micro
batch and a random column order per table.

Usage (on the server):
    python scripts/train_col_ssl.py train --name colssl_v1 \
        --prior_dir $DATA_ROOT/prior/<encoder prior> --val_prior_dir $DATA_ROOT/prior/clf_stage1_val_gp16_graphs \
        --device cuda:0

    python scripts/train_col_ssl.py eval --ckpt $DATA_ROOT/checkpoints/col_ssl/colssl_v1/last.ckpt \
        --prior_dir $DATA_ROOT/prior/clf_stage1_val_gp16_graphs --device cuda:0

Label directories default to ``$DATA_ROOT/col_ssl_labels/<prior dir name>``. A run resumes from ``last.ckpt`` in
its checkpoint directory, so a new experiment needs a new ``--name``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from tabicl._colssl import (
    ColSSL,
    ColumnEncoder,
    SSLBatchFiles,
    SSLMetrics,
    TaskSpec,
    default_tasks,
    list_batch_files,
    load_col_ssl,
    make_micro_batch,
    micro_batch_indices,
    passthrough,
    ssl_loss,
)

DATA_ROOT = Path("/data/yzk/tableicl")
LABEL_ROOT = DATA_ROOT / "col_ssl_labels"
DEFAULT_INIT = DATA_ROOT / "checkpoints" / "tabiclv2-clf" / "stage1_gp16" / "step-10000.ckpt"
DEFAULT_VAL = DATA_ROOT / "prior" / "clf_stage1_val_gp16_graphs"


# ---- helpers


def _str2bool(v: str) -> bool:
    if v.lower() in ("true", "1", "yes"):
        return True
    if v.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got {v}")


def _label_dir(prior_dir: Path, label_dir: Optional[Path]) -> Path:
    return label_dir if label_dir is not None else LABEL_ROOT / Path(prior_dir).name


def _args_dict(args: argparse.Namespace) -> dict:
    """Picklable / loggable copy of the CLI arguments (no subcommand function, paths as strings)."""
    return {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "func"}


def _parse_weights(items: Optional[List[str]]) -> Optional[Dict[str, float]]:
    """``["R1=2", "C4=0.5"]`` -> ``{"R1": 2.0, "C4": 0.5}``."""
    if not items:
        return None
    return {k: float(v) for k, v in (item.split("=") for item in items)}


def _lr_factor(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


def _mean_stats(rows: List[Dict[str, float]]) -> Dict[str, float]:
    keys = sorted({k for r in rows for k in r})
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}


def _micro_batches(batch: dict, args: argparse.Namespace, keys: List[str], generator=None):
    """Augmented micro batches of one prior batch file."""
    for idx in micro_batch_indices(batch["seq_lens"], batch["train_sizes"], args.micro_batch_size):
        yield make_micro_batch(
            batch["X"][idx],
            batch["y"][idx],
            batch["d"][idx],
            int(batch["train_sizes"][idx[0]]),
            [batch["labels"][i] for i in idx.tolist()],
            keys,
            max_rows=args.max_rows,
            min_rows=args.min_rows,
            permute_cols=args.permute_cols,
            generator=generator,
            hop_k=args.hop_k,
        )


def _to_device(X, y, d, targets, device):
    return (
        X.to(device, non_blocking=True),
        y.to(device, non_blocking=True),
        d.to(device, non_blocking=True),
        {k: v.to(device, non_blocking=True) for k, v in targets.items()},
    )


@torch.no_grad()
def _evaluate(
    model: ColSSL,
    files: list,
    args: argparse.Namespace,
    device: torch.device,
    d_bins: Optional[List[int]] = None,
) -> Dict[str, float]:
    """SSL metrics on ``files`` with a fixed augmentation; ``d_bins`` adds metrics per feature-count bin."""
    model.eval()
    keys = [t.key for t in model.tasks]
    eval_args = argparse.Namespace(**{**vars(args), "min_rows": None})  # fixed sample size
    generator = torch.Generator().manual_seed(0)
    edges = [0] + list(d_bins or []) + [10**9]
    bins = {f"d{lo + 1}-{hi}" if hi < 10**9 else f"d>{lo}": (lo, hi) for lo, hi in zip(edges[:-1], edges[1:])}
    metrics = {"all": SSLMetrics(model.tasks)} | ({name: SSLMetrics(model.tasks) for name in bins} if d_bins else {})
    losses = []
    loader = DataLoader(
        SSLBatchFiles(files, shuffle=False), batch_size=None, num_workers=args.num_workers, collate_fn=passthrough
    )
    for batch in loader:
        for X, y, d, targets in _micro_batches(batch, eval_args, keys, generator):
            X, y, d, targets = _to_device(X, y, d, targets, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
                _, logits = model(X, y, d)
            losses.append(ssl_loss(logits, targets, model.tasks)[1]["loss"])
            metrics["all"].update(logits, targets)
            if d_bins:
                for name, (lo, hi) in bins.items():
                    sel = (d > lo) & (d <= hi)
                    if sel.any():
                        metrics[name].update({k: v[sel] for k, v in logits.items()}, {k: v[sel] for k, v in targets.items()})
    model.train()
    out = {"loss": float(np.mean(losses))} | metrics.pop("all").compute()
    for name, m in metrics.items():
        out |= {f"{name}/{k}": v for k, v in m.compute().items()}
    return out


def _print_metrics(prefix: str, m: Dict[str, float]) -> None:
    main = {k: v for k, v in m.items() if not k.startswith("d") and not k.endswith("/n")}
    print(prefix + " " + " ".join(f"{k}={v:.3f}" for k, v in main.items()), flush=True)


# ---- train


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ckpt_dir = args.ckpt_dir or DATA_ROOT / "checkpoints" / "col_ssl" / args.name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_files = list_batch_files(args.prior_dir, _label_dir(args.prior_dir, args.label_dir))[args.train_file_start :]
    if args.max_train_files:
        train_files = train_files[: args.max_train_files]
    val_files = list_batch_files(args.val_prior_dir, _label_dir(args.val_prior_dir, args.val_label_dir), args.val_max_files)
    # files the encoder trains on, evaluated like val: the gap to val measures how much the encoder memorizes
    train_eval_files = train_files[: args.train_eval_files]
    train_set = SSLBatchFiles(train_files, shuffle=True, seed=args.seed)

    last = ckpt_dir / "last.ckpt"
    resume = torch.load(last, map_location="cpu", weights_only=False) if last.exists() else None
    tasks = default_tasks(hop_k=args.hop_k, keys=args.tasks)
    if resume is not None:
        # a resumed run keeps the task list (and so the heads) it was started with; default_tasks may have grown since
        saved = [TaskSpec(**t) for t in resume["tasks"]]
        if args.tasks is not None and [t.key for t in tasks] != [t.key for t in saved]:
            raise SystemExit(f"--tasks {args.tasks} differs from the tasks of {last}: {[t.key for t in saved]}")
        tasks = saved
    keys = [t.key for t in tasks]
    weights = _parse_weights(args.loss_weights)
    enc_kwargs = dict(
        row_rope=args.row_rope,
        set_num_blocks=args.set_num_blocks,
        set_dim=args.set_dim,
        pair_rank=args.pair_rank,
        pair_dim=args.pair_dim,
        recompute=args.recompute,
    )
    if args.init_ckpt.lower() == "none":
        encoder, backbone_lr = ColumnEncoder(**enc_kwargs), None
    else:
        encoder, backbone_lr = ColumnEncoder.from_tabicl_checkpoint(args.init_ckpt, **enc_kwargs), args.backbone_lr
    model = ColSSL(encoder, tasks).to(device)
    if args.freeze_backbone:
        if backbone_lr is None:
            raise SystemExit("--freeze_backbone needs a pretrained --init_ckpt")
        print(f"froze {model.freeze_backbone() / 1e6:.2f}M TF_col / TF_row parameters", flush=True)
    opt = torch.optim.AdamW(model.param_groups(args.lr, backbone_lr, args.weight_decay), betas=(0.9, 0.95))

    steps_per_epoch = len(train_files) // args.files_per_step
    if steps_per_epoch == 0:
        raise SystemExit(f"{len(train_files)} train files < --files_per_step {args.files_per_step}")
    total = args.epochs * steps_per_epoch
    step = 0
    if resume is not None:
        model.load_state_dict(resume["state_dict"])
        opt.load_state_dict(resume["optimizer"])
        step = resume["step"]
        del resume
        print(f"resuming {args.name} at step {step}", flush=True)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"{len(train_files)} train files ({train_files[0][0].name} ..), {len(val_files)} val files, {total} steps, "
        f"{n_params / 1e6:.2f}M trainable parameters, "
        f"tasks {[t.feat_id or t.y_id for t in tasks]}",
        flush=True,
    )

    run = None
    if args.swanlab_project:
        import swanlab

        run = swanlab.init(project=args.swanlab_project, experiment_name=args.name, config=_args_dict(args))

    def save() -> None:
        torch.save(model.checkpoint_dict() | {"optimizer": opt.state_dict(), "step": step, "args": _args_dict(args)}, last)

    model.train()
    rows, t0 = [], time.time()
    start_epoch = step // steps_per_epoch
    for epoch in range(start_epoch, args.epochs):
        train_set.set_epoch(epoch)
        loader = DataLoader(
            train_set,
            batch_size=None,
            num_workers=args.num_workers,
            prefetch_factor=4 if args.num_workers > 0 else None,
            collate_fn=passthrough,
        )
        skip = step - epoch * steps_per_epoch  # files already used in this epoch before a resume
        file_iter = iter(loader)
        for _ in range(skip * args.files_per_step):
            next(file_iter)
        while step < (epoch + 1) * steps_per_epoch:
            micro = [mb for _ in range(args.files_per_step) for mb in _micro_batches(next(file_iter), args, keys)]
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * _lr_factor(step, total, args.warmup)
            opt.zero_grad(set_to_none=True)
            step_stats = []
            for X, y, d, targets in micro:
                X, y, d, targets = _to_device(X, y, d, targets, device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp):
                    _, logits = model(X, y, d)
                loss, stats = ssl_loss(logits, targets, tasks, weights)
                (loss / len(micro)).backward()
                step_stats.append(stats)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            step += 1
            rows.append(_mean_stats(step_stats) | {"grad_norm": float(grad_norm)})

            if step % args.log_every == 0:
                m = _mean_stats(rows)
                rows = []
                ms = (time.time() - t0) / args.log_every * 1000
                accs = " ".join(f"{k}={v:.3f}" for k, v in m.items() if k.endswith(("/acc", "/mae")))
                print(f"step {step}/{total} ep {epoch} loss {m['loss']:.3f} {accs} {ms:.0f} ms/step", flush=True)
                t0 = time.time()
                if run is not None:
                    lr = {f"train/lr{i}": g["lr"] for i, g in enumerate(opt.param_groups)}
                    swanlab.log({f"train/{k}": v for k, v in m.items()} | lr, step=step)
            if step % args.eval_every == 0 or step == total:
                m = _evaluate(model, val_files, args, device)
                _print_metrics("  val", m)
                if run is not None:
                    swanlab.log({f"val/{k}": v for k, v in m.items()}, step=step)
                if train_eval_files:
                    m = _evaluate(model, train_eval_files, args, device)
                    _print_metrics("  train files", m)
                    if run is not None:
                        swanlab.log({f"train_eval/{k}": v for k, v in m.items()}, step=step)
                save()
            elif step % args.save_every == 0:
                save()
    save()
    print(f"saved {last}", flush=True)


# ---- eval


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model, ckpt = load_col_ssl(args.ckpt)
    model.to(device)
    targs = argparse.Namespace(**ckpt["args"])
    targs.num_workers, targs.amp = args.num_workers, args.amp
    if args.max_rows is not None:
        targs.max_rows = args.max_rows
    files = list_batch_files(args.prior_dir, _label_dir(args.prior_dir, args.label_dir), args.max_files)
    m = _evaluate(model, files, targs, device, d_bins=args.d_bins)
    print(f"{args.ckpt} (step {ckpt['step']}) on {len(files)} files of {args.prior_dir}")
    for k, v in m.items():
        print(f"  {k:28s} {v:.4f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"ckpt": str(args.ckpt), "step": ckpt["step"], "prior_dir": str(args.prior_dir)} | m, indent=1))
        print(f"wrote {args.out}")


# ---- cli


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train", help="SSL-train the column encoder")
    p.add_argument("--name", required=True)
    p.add_argument("--prior_dir", type=Path, required=True, help="Prior batches the encoder is trained on")
    p.add_argument("--label_dir", type=Path, default=None, help="Default: col_ssl_labels/<prior dir name>")
    p.add_argument("--val_prior_dir", type=Path, default=DEFAULT_VAL)
    p.add_argument("--val_label_dir", type=Path, default=None)
    p.add_argument(
        "--train_file_start",
        type=int,
        default=0,
        help="Skip the first prior files (e.g. 3000: from-scratch 3000-step injection runs train on files 0-2999)",
    )
    p.add_argument("--max_train_files", type=int, default=None)
    p.add_argument("--val_max_files", type=int, default=20)
    p.add_argument("--train_eval_files", type=int, default=20, help="Training files also evaluated at every eval")
    p.add_argument("--ckpt_dir", type=Path, default=None, help="Default: checkpoints/col_ssl/<name>")
    p.add_argument("--init_ckpt", default=str(DEFAULT_INIT), help="TabICL checkpoint for TF_col / TF_row, or 'none'")
    # tasks
    p.add_argument(
        "--tasks", nargs="+", default=None, help="Task keys to train (merge conv hop strength func value synergy)"
    )
    p.add_argument(
        "--hop_k",
        type=int,
        default=3,
        help="Hop classes: 0 .. K-1, >= K, disconnected (>= 4 hops is ~0.2%% of pairs on the stage-1 val prior)",
    )
    p.add_argument("--loss_weights", nargs="+", default=None, help="Per CSV task, e.g. R1=2 C4=0.5 (default 1)")
    # encoder
    p.add_argument("--row_rope", type=_str2bool, default=True, help="Keep TF_row's RoPE over column positions")
    p.add_argument("--set_num_blocks", type=int, default=3)
    p.add_argument("--set_dim", type=int, default=256)
    p.add_argument("--pair_rank", type=int, default=32, help="Rank of the row-pooled pair statistic, 0 = none")
    p.add_argument("--freeze_backbone", type=_str2bool, default=False, help="Freeze TF_col / TF_row from --init_ckpt")
    p.add_argument("--pair_dim", type=int, default=128)
    p.add_argument("--recompute", type=_str2bool, default=False)
    # data and augmentation
    p.add_argument("--files_per_step", type=int, default=1, help="Prior batch files per optimizer step")
    p.add_argument("--micro_batch_size", type=int, default=8)
    p.add_argument("--max_rows", type=int, default=512, help="Training rows kept per table (random subset)")
    p.add_argument("--min_rows", type=int, default=64, help="Lower end of the random number of kept rows")
    p.add_argument("--permute_cols", type=_str2bool, default=True)
    # optimization
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-3, help="New modules (and everything without --init_ckpt)")
    p.add_argument("--backbone_lr", type=float, default=1e-4, help="TF_col / TF_row copied from --init_ckpt")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--amp", type=_str2bool, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--swanlab_project", default="TabICLv2-colssl")
    p.set_defaults(func=train)

    p = sub.add_parser("eval", help="SSL metrics of a trained encoder")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--prior_dir", type=Path, default=DEFAULT_VAL)
    p.add_argument("--label_dir", type=Path, default=None)
    p.add_argument("--max_files", type=int, default=None)
    p.add_argument("--max_rows", type=int, default=None, help="Default: the training value")
    p.add_argument("--d_bins", type=int, nargs="*", default=[10, 30, 60], help="Upper edges of feature-count bins")
    p.add_argument("--out", type=Path, default=None, help="Write the metrics as JSON")
    p.add_argument("--amp", type=_str2bool, default=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num_workers", type=int, default=2)
    p.set_defaults(func=evaluate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
