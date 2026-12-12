"""Train a bounded, class-equivariant gain on the analytic posterior write.

    GPUS=1,2 CACHE=a176_smoke STEPS=2 VAL_STEPS=1 bash scripts/train_selective_gate.sh a177_smoke 0 0
    CACHE=a176_gate STEPS=192 SAVE=96 bash scripts/train_selective_gate.sh a177_gate 0 0
    CACHE=a176_gate STEPS=192 SAVE=96 bash scripts/train_selective_gate.sh a177_joint 2 0.1

All inputs come from cache_selective_gate.py. The GP16 teacher states are
available only to the objective. At zero updates the student is the tested
fixed leave-one-out intervention, including the original K labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Iterator

import swanlab
import torch
from torch import Tensor, nn
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from _selective_posterior_gate import Evidence, PosteriorGate
from train_selective import _lr, _snapshot
from tabicl._model._anchor_adapter import representation_loss
from tabicl._model.learning import ICLearning
from tabicl._model.tabicl import TabICL
from tabicl.train._train_config import build_selective_parser


# ---- Teacher, student and matched positions
METRICS = ("loss", "kl", "ce", "accuracy", "teacher_ce", "states", "fraction")


class Head(nn.Module):
    """Learn the two coefficients of the posterior geometry before the first block."""

    def __init__(self, predictor: ICLearning, adapter: PosteriorGate, observe: int):
        super().__init__()
        self.predictor, self.reader, self.observe = predictor, adapter, observe

    def forward(self, h: Tensor, labels: Tensor, evidence: Evidence) -> tuple[Tensor, Tensor | None]:
        """Apply one update per real support or query using the same coefficients."""
        k = labels.size(1)
        delta = self.reader(evidence)
        y = self.predictor.y_encoder(labels.float())
        rows = torch.cat((h[:, :k].float() + y, h[:, k:].float()), dim=1) + delta
        hidden = None
        for i, block in enumerate(self.predictor.tf_icl.blocks, 1):
            rows = block(rows, train_size=k)
            if i == self.observe:
                hidden = rows[:, :k]
        query = rows[:, k:]
        if self.predictor.norm_first:
            query = self.predictor.ln(query)
        return self.predictor.decoder(query).float(), hidden


def _objective(student: nn.Module, batch: dict, args: argparse.Namespace) -> tuple[Tensor, Tensor]:
    target, logits = batch["target"], batch["teacher"]
    evidence = Evidence.prepare(*[batch[name] for name in ("scores", "predicted", "write", "local", "counts", "size")])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred, hidden = student(batch["inputs"], batch["active"], evidence)
    t = args.teacher_temp
    kl = F.kl_div((pred / t).log_softmax(-1), (logits / t).softmax(-1), reduction="none")
    kl = kl.sum(-1).mean() * t**2
    ce = F.cross_entropy(pred.flatten(0, 1), target.flatten())
    if hidden is not None:
        state_loss = representation_loss(hidden, batch["states"])
    else:
        state_loss = kl.new_zeros(())
    loss = args.teacher_weight * kl + (1 - args.teacher_weight) * ce + args.anchor_state_weight * state_loss
    with torch.no_grad():
        accuracy = pred.argmax(-1).eq(target).float().mean()
        full = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        frac = (batch["active"].size(1) / batch["counts"].sum(-1).float()).mean()
        stats = torch.stack((loss.detach(), kl.detach(), ce.detach(), accuracy, full, state_loss.detach(), frac))
    return loss, stats


# ---- Never repeat, augment or change cached tasks between training arms
def _stream(args: argparse.Namespace, split: str, sha: str, rank: int, world: int) -> Iterator[dict]:
    folder = Path(args.row_cache)
    meta = json.loads((folder / "config.json").read_text())
    first = args.first_shard * 8 if split == "train" else 0
    count = args.max_steps if split == "train" else args.val_steps
    if (meta["sha"] != sha or meta["version"] != 1 or meta["address"] != "loo"
            or meta["group"] != 16 or meta["micro"] != 8 or meta["states"] != args.anchor_observe
            or meta["divisors"] != args.anchor_divisors or first + count * world > 8 * meta[split]):
        raise ValueError("Incompatible teacher or insufficient immutable synthetic tasks")
    for idx in range(first + rank, first + world * count, world):
        source = folder / split / f"episode_{idx:06d}.pt"
        data = torch.load(source, map_location="cpu", weights_only=True)
        if data["index"] != idx or data["split"] != split or data["sha"] != sha:
            raise ValueError(f"Mismatched episode {source}")
        batch = data["batch"]
        if len(batch["target"]) != 8 or batch["active"].size(1) > args.active_rows:
            raise ValueError("Invalid episode size")
        yield {key: value.cuda() for key, value in batch.items() if key != "ids"}


def _report(values: Tensor, stage: str, step: int, args: argparse.Namespace, **extra: float) -> None:
    dist.all_reduce(values)
    if dist.get_rank() == 0:
        row = {f"{stage}/{k}": v for k, v in zip(METRICS, (values / dist.get_world_size()).tolist())}
        row.update(extra)
        print(json.dumps({"step": step, **row}, allow_nan=False), flush=True)
        if args.wandb_log:
            swanlab.log(row, step=step)


@torch.no_grad()
def _validate(head: Head, batches: list, args: argparse.Namespace, step: int) -> None:
    head.eval()
    stats = torch.zeros(len(METRICS), device="cuda")
    for batch in batches:
        stats += _objective(head, batch, args)[1]
    _report(stats / len(batches), "valid", step, args)
    head.train()


def _input_state(args: argparse.Namespace) -> tuple:
    path = Path(args.checkpoint_path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"]["dropout"] or state["config"]["max_classes"] != 10:
        raise ValueError("Use the deterministic native v2 teacher")
    model = TabICL(**state["config"])
    model.load_state_dict(state["state_dict"])
    model.requires_grad_(False).eval()
    depth = args.anchor_observe if args.anchor_state_weight else 0
    if max(depth, args.anchor_adapt_blocks) > len(model.icl_predictor.tf_icl.blocks):
        raise ValueError("The requested prefix is longer than the teacher")
    adapter = PosteriorGate(width=args.reader_width, limit=args.anchor_relative_limit)
    for layer in model.icl_predictor.tf_icl.blocks[:args.anchor_adapt_blocks]:
        layer.requires_grad_(True)
    head = Head(model.icl_predictor, adapter, depth).cuda().train()
    return model, head, sha, state["config"]


# ---- Distributed training
def _train(args: argparse.Namespace, rank: int, world: int) -> None:
    torch.manual_seed(args.torch_seed + rank)
    model, head, sha, config = _input_state(args)
    student = DDP(head, device_ids=[torch.cuda.current_device()], gradient_as_bucket_view=True)
    groups = [dict(params=head.reader.parameters(), factor=args.reader_lr / args.lr)]
    trainable = [p for p in head.predictor.parameters() if p.requires_grad]
    if trainable:
        groups.append(dict(params=trainable, factor=1.))
    optimizer = torch.optim.AdamW(
        groups, lr=args.lr, betas=(args.beta1, args.beta2), weight_decay=args.weight_decay, fused=True
    )
    if rank == 0:
        files = [Path(__file__), Path(__file__).with_name("train_selective.py"),
                 Path(__file__).with_suffix(".sh"), Path(__file__).with_name("_selective_posterior_gate.py"),
                 Path(args.row_cache) / "config.json"]
        root = Path(__file__).resolve().parents[1] / "src/tabicl"
        files += [root / "train/_train_config.py", *sorted((root / "_model").glob("*.py"))]
        hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        meta = dict(
            **vars(args), teacher_sha256=sha, input_sha256=sha, world_size=world,
            reader_parameters=sum(p.numel() for p in head.reader.parameters()),
            adapted_parameters=sum(p.numel() for p in trainable),
        )
        with (Path(args.checkpoint_dir) / "experiment.json").open("x") as fp:
            json.dump(dict(**meta, hashes=hashes), fp, indent=2, default=str)
        if args.wandb_log:
            session = swanlab.init(
                log_dir=args.wandb_dir, project=args.wandb_project, name=args.wandb_name,
                config=meta, mode=args.wandb_mode,
            )
            with (Path(args.checkpoint_dir) / "wand_id.txt").open("x") as fp:
                fp.write(session.id)
    stream = _stream(args, "train", sha, rank, world)
    val_stream = _stream(args, "val", sha, rank, world)
    validation = list(val_stream)
    _validate(head, validation, args, 0)
    dist.barrier()
    started = time.perf_counter()
    totals = torch.zeros(len(METRICS), device="cuda")
    count = 0
    for step in range(1, args.max_steps + 1):
        batch = next(stream)
        rate = _lr(args, step)
        for group in optimizer.param_groups:
            group["lr"] = rate * group["factor"]
        optimizer.zero_grad(set_to_none=True)
        loss, stats = _objective(student, batch, args)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), args.gradient_clipping, error_if_nonfinite=True)
        optimizer.step()
        totals += stats
        count += 1
        if step == 1 or step % 10 == 0 or step == args.max_steps:
            _report(totals / count, "train", step, args, lr=rate, grad_norm=float(norm),
                    elapsed=time.perf_counter() - started, peak_gb=torch.cuda.max_memory_allocated() / 1e9)
            totals.zero_()
            count = 0
        if step % args.save_perm_every == 0 or step == args.max_steps:
            _validate(head, validation, args, step)
            if rank == 0:
                _snapshot(model, head, config, args, step, sha)
            dist.barrier()
    if rank == 0:
        if args.wandb_log:
            swanlab.finish()
        print(f"DONE {args.max_steps} steps in {time.perf_counter() - started:.1f} seconds", flush=True)


def main() -> None:
    """Validate GP16 grouping and create only new checkpoint directories."""
    args = build_selective_parser().parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    args.anchor_divisors = list(map(int, args.anchor_divisors.split(",")))
    if (args.selective_mode != "posterior_gate" or args.anchor_adapt_blocks < 0
            or args.freeze_icl != (args.anchor_adapt_blocks == 0) or args.anchor_state_weight < 0
            or args.anchor_observe != 2 or args.anchor_divisors != [4, 2, 8] or args.active_schedule
            or not args.only_load_model or not args.amp or args.dtype != "bfloat16"
            or args.batch_size != 8 * world or args.micro_batch_size != 8 or args.batch_size_per_gp != 16
            or not 0 < args.anchor_relative_limit <= .5
            or not 0 <= args.teacher_weight <= 1 or args.first_shard < 0 or not 0 <= args.warmup_proportion <= 1
            or min(args.max_steps, args.save_perm_every, args.val_steps, args.active_rows, args.teacher_temp,
                   args.lr, args.reader_lr, args.reader_width) <= 0):
        raise ValueError("Invalid multi-budget anchor training recipe")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        if rank == 0:
            Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=False)
        dist.barrier()
        _train(args, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
