"""Fit the sparse anchor adapter on frozen GP16 rows with a paired full teacher.

In the A800 Conda environment:
    STEPS=256 bash scripts/train_selective_anchor.sh a85_pilot keys 0 0
    STEPS=256 bash scripts/train_selective_anchor.sh a86_joint keys 2 0.2

Read immutable cached row vectors, train with a mixture of support fractions
and produce inference snapshots in fresh directories. Optional state targets
are provided by a separate, frozen copy of the teacher's initial blocks.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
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

from train_selective import _batch, _lr, _micros, _snapshot
from tabicl._model._anchor_adapter import AnchorAdapter, anchor_logits, representation_loss
from tabicl._model._transport import _gather
from tabicl._model.learning import ICLearning
from tabicl._model.tabicl import TabICL
from tabicl.train._train_config import build_selective_parser


# ---- Teacher, student and matched positions
METRICS = ("loss", "kl", "ce", "accuracy", "teacher_ce", "states", "fraction")


class Head(nn.Module):
    """Single-context student. Keep the teacher copy outside the DDP module."""

    def __init__(self, predictor: ICLearning, adapter: AnchorAdapter, observe: int):
        super().__init__()
        self.predictor, self.reader, self.observe = predictor, adapter, observe

    def forward(
        self, rows: Tensor, labels: Tensor, ids: Tensor, seed: int, raw: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Use the same forward without teacher information at prediction time."""
        return anchor_logits(self.predictor, self.reader, rows, labels, ids, seed, raw, self.observe)


class FrozenPrefix(nn.Module):
    """Copy only the original weights necessary to supervise the chosen support rows."""

    def __init__(self, predictor: ICLearning, depth: int):
        super().__init__()
        self.embed = deepcopy(predictor.y_encoder)
        self.blocks = deepcopy(predictor.tf_icl.blocks[:depth])
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, rows: Tensor, labels: Tensor, ids: Tensor) -> Tensor:
        """Queries cannot change support states, so skip the teacher query suffix."""
        h = rows[:, :labels.size(1)] + self.embed(labels.float())
        for block in self.blocks:
            h = block(h, train_size=labels.size(1))
        return _gather(h, ids)


def _objective(
    student: nn.Module, prefix: FrozenPrefix | None, batch: tuple, args: argparse.Namespace, seed: int,
) -> tuple[Tensor, Tensor]:
    rows, labels, ids, target, logits, *features = batch
    with torch.autocast("cuda", dtype=torch.bfloat16):
        reference = prefix(rows, labels, ids) if prefix is not None else None
        pred, hidden = student(rows, labels, ids, seed, *features)
    t = args.teacher_temp
    kl = F.kl_div((pred / t).log_softmax(-1), (logits / t).softmax(-1), reduction="none")
    kl = kl.sum(-1).mean() * t**2
    ce = F.cross_entropy(pred.flatten(0, 1), target.flatten())
    if hidden is not None and reference is not None:
        state_loss = representation_loss(hidden, reference)
    else:
        state_loss = kl.new_zeros(())
    loss = args.teacher_weight * kl + (1 - args.teacher_weight) * ce + args.anchor_state_weight * state_loss
    with torch.no_grad():
        accuracy = pred.argmax(-1).eq(target).float().mean()
        full = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        frac = kl.new_tensor(ids.size(1) / labels.size(1))
        stats = torch.stack((loss.detach(), kl.detach(), ce.detach(), accuracy, full, state_loss.detach(), frac))
    return loss, stats


# ---- Independent budget schedule
def _sample(stream: Iterator[dict], args: argparse.Namespace, pos: int, rank: int, seed: int) -> tuple:
    data = next(stream)
    divisors = args.anchor_divisors
    divisor = divisors[(pos + rank) % len(divisors)]
    budget = min(args.active_rows, max(1, math.ceil(data["n"] / divisor)))
    return _batch(data, budget, seed)


def _report(values: Tensor, stage: str, step: int, args: argparse.Namespace, **extra: float) -> None:
    dist.all_reduce(values)
    if dist.get_rank() == 0:
        row = {f"{stage}/{k}": v for k, v in zip(METRICS, (values / dist.get_world_size()).tolist())}
        row.update(extra)
        print(json.dumps({"step": step, **row}, allow_nan=False), flush=True)
        if args.wandb_log:
            swanlab.log(row, step=step)


@torch.no_grad()
def _validate(head: Head, prefix: FrozenPrefix | None, batches: list, args: argparse.Namespace, step: int) -> None:
    head.eval()
    stats = torch.zeros(len(METRICS), device="cuda")
    for i, batch in enumerate(batches):
        stats += _objective(head, prefix, batch, args, args.torch_seed + i)[1]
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
        raise ValueError("Too many initial blocks")
    adapter = AnchorAdapter(
        model.icl_predictor.decoder[0].in_features, args.reader_width, args.anchor_geometry,
        feature_only=args.anchor_feature_only, relative_limit=args.anchor_relative_limit,
    )
    if "reader" in state:
        if state["reader"]["config"] != adapter.config or state["selective"]["mode"] != args.selective_mode:
            raise ValueError("Incompatible adapter for warm start")
        adapter.load_state_dict(state["reader"]["state_dict"])
    teacher_sha = state.get("selective", {}).get("teacher_sha256", sha)
    prefix = None
    if depth:
        source = model
        if teacher_sha != sha:
            original = path.parents[2] / "official/tabicl-classifier-v2-20260212.ckpt"
            if hashlib.sha256(original.read_bytes()).hexdigest() != teacher_sha:
                raise ValueError("Missing original teacher")
            source = TabICL(**state["config"])
            source.load_state_dict(torch.load(original, map_location="cpu", weights_only=True)["state_dict"])
        prefix = FrozenPrefix(source.icl_predictor, depth).cuda()
    for layer in model.icl_predictor.tf_icl.blocks[:args.anchor_adapt_blocks]:
        layer.requires_grad_(True)
    head = Head(model.icl_predictor, adapter, depth).cuda().train()
    return model, head, prefix, teacher_sha, sha, state["config"]


# ---- Distributed training
def _train(args: argparse.Namespace, rank: int, world: int) -> None:
    torch.manual_seed(args.torch_seed + rank)
    model, head, prefix, sha, source_sha, config = _input_state(args)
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
                 Path(__file__).with_suffix(".sh")]
        root = Path(__file__).resolve().parents[1] / "src/tabicl"
        files += [root / "train/_train_config.py", *sorted((root / "_model").glob("*.py"))]
        hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        meta = dict(
            **vars(args), teacher_sha256=sha, input_sha256=source_sha, world_size=world,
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
    stream = _micros(args, "train", sha, rank, world)
    val_stream = _micros(args, "val", sha, rank, world)
    validation = [_sample(val_stream, args, i, rank, 100_000 + i * args.batch_size + rank * 8)
                  for i in range(args.val_steps)]
    _validate(head, prefix, validation, args, 0)
    dist.barrier()
    started = time.perf_counter()
    totals = torch.zeros(len(METRICS), device="cuda")
    count = 0
    for step in range(1, args.max_steps + 1):
        seed = args.torch_seed + step * args.batch_size + rank * args.micro_batch_size
        batch = _sample(stream, args, step - 1, rank, seed)
        rate = _lr(args, step)
        for group in optimizer.param_groups:
            group["lr"] = rate * group["factor"]
        optimizer.zero_grad(set_to_none=True)
        loss, stats = _objective(student, prefix, batch, args, seed)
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
            _validate(head, prefix, validation, args, step)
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
    if (args.selective_mode != "anchor_" + args.anchor_geometry or args.anchor_adapt_blocks < 0
            or args.freeze_icl != (args.anchor_adapt_blocks == 0) or args.anchor_state_weight < 0
            or args.anchor_observe < 1 or min(args.anchor_divisors) < 2 or args.active_schedule
            or not args.only_load_model or not args.amp or args.dtype != "bfloat16"
            or args.batch_size != 8 * world or args.micro_batch_size != 8 or args.batch_size_per_gp != 16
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
