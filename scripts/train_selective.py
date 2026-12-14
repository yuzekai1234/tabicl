"""Fit a selective ICL head to a frozen full-context teacher on A800-80G-8.

From the isolated deployment, with Conda environment tabicl and precomputed
scripts/cache_selective.sh shards, run:
    bash scripts/train_selective.sh pilot transfer_same_0 128 128 1e-5

Only the student gets gradients. Each DDP rank consumes a different source file
and exactly one contiguous eight-table microbatch per step. Validation never
reads from the training split. Output checkpoints are inference snapshots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Iterator

import swanlab
import torch
from torch import Tensor, nn
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from tabicl._model._panels import panel_logits
from tabicl._model._feature_reader import FeatureReader
from tabicl._model._fusion import EvidenceFusion
from tabicl._model._context_router import ContextRouter
from tabicl._model._partition import Partition
from tabicl._model._partition_plan import build_partition
from tabicl._model._regional_mixer import RegionalMixer
from tabicl._model._pages import batched_pages
from tabicl._model._prefix import prefix_logits
from tabicl._model._reader import ResidualReader
from tabicl._model._selective import stratified_indices
from tabicl._model._transport import _gather, transport_logits
from tabicl._model.learning import ICLearning
from tabicl._model.tabicl import TabICL
from tabicl.prior._genload import LoadPriorDataset
from tabicl.train._train_config import build_selective_parser


# ---- Verified row shards
def _micros(
    args: argparse.Namespace, split: str, sha: str, rank: int, world: int
) -> Iterator[dict]:
    """Load one file at a time. Workers never wrap around or reuse train records."""
    first = args.first_shard if split == "train" else 0
    steps = args.max_steps if split == "train" else args.val_steps
    folder = Path(args.row_cache) / split
    for idx in range(first + rank, first + world * math.ceil(steps / 8), world):
        data = torch.load(folder / f"batch_{idx:06d}.pt", map_location="cpu", weights_only=True)
        if data["sha256"] != sha or data["file"] != idx or len(data["micros"]) != 8:
            raise ValueError("Invalid row shard or incompatible teacher")
        source = None
        if args.selective_mode in (
            "reader_geometry", "reader_features", "reader_fusion", "reader_router", "reader_mixer", "anchor_raw",
        ):
            source = LoadPriorDataset(
                data["source"], batch_size=8, start_from=idx, delete_after_load=False, timeout=0,
            )
        for micro in data["micros"]:
            if len(micro["rows"]) != args.micro_batch_size:
                raise ValueError("Invalid microbatch in row cache")
            if source is not None:
                x, y, d, length, n = [t.to_padded_tensor(0.) if t.is_nested else t for t in next(source)]
                if not torch.equal(micro["y"], y.long()) or not (n == micro["n"]).all():
                    raise ValueError("Cached task and original prior are out of alignment")
                micro["raw"] = x[:, :int(length[0]), :int(d.max())].float()
            yield micro


def _batch(micro: dict, k: int, seed: int) -> tuple[Tensor, ...]:
    """Select the active rows before the forward pass using support labels only."""
    n = micro["n"]
    labels = micro["y"][:, :n]
    ids = torch.stack([stratified_indices(y, min(k, n), seed + i) for i, y in enumerate(labels)])
    values = (
        micro["rows"].cuda().float(),
        labels.cuda(),
        ids.cuda(),
        micro["y"][:, n:].cuda(),
        micro["teacher"].cuda(),
    )
    return (*values, micro["raw"].cuda()) if "raw" in micro else values


# ---- Student forwards
class Student(nn.Module):
    """Trainable ICL head on frozen support and query row vectors."""

    def __init__(
        self,
        predictor: ICLearning,
        mode: str,
        reader: ResidualReader | FeatureReader | EvidenceFusion | ContextRouter | RegionalMixer | None = None,
        encoder: TabICL | None = None,
    ):
        super().__init__()
        self.predictor = predictor
        self.mode = mode
        self.reader = reader
        if isinstance(reader, (FeatureReader, EvidenceFusion, ContextRouter, RegionalMixer)):
            if encoder is None:
                raise ValueError("The feature reader requires a frozen active-row encoder")
            self.col, self.row = encoder.col_embedder, encoder.row_interactor

    @torch.no_grad()
    def _encode_active(self, raw: Tensor, labels: Tensor, ids: Tensor) -> Tensor:
        """Re-encode the actual limited context, matching the inputs at evaluation."""
        n = labels.size(1)
        x = torch.cat((_gather(raw[:, :n], ids), raw[:, n:]), dim=1)
        target = labels.gather(1, ids).float()
        with torch.autocast(raw.device.type, enabled=False):
            # Use the batched path even in validation. The frozen official
            # checkpoint has zero dropout. Bound peak memory for longer tasks.
            chunk = max(1, min(8, 8192 // x.size(1)))
            parts = []
            for features, y in zip(x.split(chunk), target.split(chunk)):
                cols = self.col._train_forward(features.float(), y, d=None, embed_with_test=False)
                parts.append(self.row._train_forward(cols, d=None))
                del cols
            return torch.cat(parts, dim=0)

    def _routed_logits(self, raw: Tensor, labels: Tensor, cap: int, seed: int) -> Tensor:
        """Use the exact inference layouts and share gradients only through the router."""
        n = labels.size(1)
        if n < 4:
            raise ValueError("At least four support rows are required for the regional router")
        k = min(cap, max(1, n // 4))
        with torch.autocast(raw.device.type, enabled=False):
            plans = [
                Partition.fit(x[:n].float(), y, self.predictor.max_classes, 4, k, seed + i, "plain")
                for i, (x, y) in enumerate(zip(raw, labels))
            ]
            weights = torch.stack([
                self.reader(plan.layout, plan.ids, x[n:]) for x, plan in zip(raw, plans)
            ])
        with torch.no_grad():
            outputs = []
            for chosen in torch.stack([p.ids for p in plans], dim=1):
                hidden = self._encode_active(raw, labels, chosen)
                observed = labels.gather(1, chosen).float()
                logits = self.predictor._icl_predictions(hidden, observed)[:, k:].float()
                outputs.append(logits)
            candidates = torch.stack(outputs, dim=2)
        return (weights.unsqueeze(-1) * candidates).sum(2)

    @torch.no_grad()
    def _region_predictions(
        self, raw: Tensor, labels: Tensor, cap: int, seed: int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Use exactly the same disjoint feature bank and local column encoders as in development."""
        n = labels.size(1)
        if n < 4:
            raise ValueError("At least four support rows are required for disjoint contexts")
        rng = random.Random(seed)
        g = rng.choice([2, 4]) if n >= 8 else 2
        k = min(cap, max(1, math.ceil(n * rng.choice([.5, .75, .9, 1.]) / g)), n // g)
        c = self.predictor.max_classes
        with torch.autocast(raw.device.type, enabled=False):
            plans = [
                build_partition(x[:n].float(), y, c, g, k, seed + i, "cover", "retain", "value")
                for i, (x, y) in enumerate(zip(raw, labels))
            ]
            mass = torch.stack([p.layout.weights(x[n:]) for x, p in zip(raw, plans)])
            if g == 4 and rng.random() < 0.5:
                take = mass.topk(2, dim=-1).indices
                mass = torch.zeros_like(mass).scatter_(-1, take, mass.gather(-1, take))
                mass = mass / mass.sum(-1, keepdim=True)
            prior = F.one_hot(labels.long(), c).float().mean(1)
        outputs, counts = [], []
        for chosen in torch.stack([p.ids for p in plans], dim=1):
            hidden = self._encode_active(raw, labels, chosen)
            observed = labels.gather(1, chosen)
            logits = self.predictor._icl_predictions(hidden, observed.float())[:, k:].float()
            outputs.append(logits)
            counts.append(F.one_hot(observed.long(), c).sum(1))
        return torch.stack(outputs, dim=2), mass, torch.stack(counts, dim=1), prior

    def forward(self, rows: Tensor, labels: Tensor, ids: Tensor, seed: int, raw: Tensor | None = None) -> Tensor:
        """Return query logits without access to query targets or teacher predictions."""
        n = labels.size(1)
        if isinstance(self.reader, RegionalMixer):
            if raw is None:
                raise ValueError("The regional mixer requires all support features")
            return self.reader(*self._region_predictions(raw, labels, ids.size(1), seed))
        if isinstance(self.reader, ContextRouter):
            if raw is None:
                raise ValueError("The context router needs the full feature memory")
            return self._routed_logits(raw, labels, ids.size(1), seed)
        if isinstance(self.reader, (FeatureReader, EvidenceFusion)):
            if raw is None:
                raise ValueError("Expected original feature memory")
            encoded = self._encode_active(raw, labels, ids)
            return self.reader(self.predictor, encoded, raw, labels, ids)
        keys, query = rows[:, :n], rows[:, n:]
        support = keys + self.predictor.y_encoder(labels.float())
        if self.reader is not None:
            return self.reader(self.predictor, support, keys, query, ids, self.mode != "reader_all", raw=raw)
        if self.mode in ("pages", "pages_mixed", "blend"):
            return batched_pages(
                self.predictor, support, keys, query, labels, ids.size(1), seed,
                mixed=self.mode != "pages", blend=self.mode == "blend",
            )
        if self.mode in ("panel", "shuffle"):
            return panel_logits(self.predictor, support, query, ids.size(1), seed, self.mode)
        if self.mode.startswith("transfer_"):
            _, mode, start = self.mode.split("_")
            return transport_logits(self.predictor, support, query, keys, labels, ids, mode, int(start))
        if self.mode == "shared" or self.mode.startswith("prefix"):
            depth = 0 if self.mode == "shared" else int(self.mode.removeprefix("prefix"))
            return prefix_logits(self.predictor, support, query, ids, depth)
        raise ValueError(f"Unknown student {self.mode}")


def _objective(
    student: nn.Module, batch: tuple[Tensor, ...], args: argparse.Namespace, seed: int
) -> tuple[Tensor, Tensor]:
    """Use task labels only in CE and accuracy; logits are distilled at a common temperature."""
    rows, labels, ids, target, teacher, *features = batch
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = student(rows, labels, ids, seed, *features)
    t = args.teacher_temp
    kl = F.kl_div((logits / t).log_softmax(-1), (teacher / t).softmax(-1), reduction="none")
    kl = kl.sum(-1).mean() * t**2
    ce = F.cross_entropy(logits.flatten(0, 1), target.flatten())
    loss = args.teacher_weight * kl + (1 - args.teacher_weight) * ce
    with torch.no_grad():
        accuracy = logits.argmax(-1).eq(target).float().mean()
        reference = F.cross_entropy(teacher.flatten(0, 1), target.flatten())
        stats = torch.stack((loss.detach(), kl.detach(), ce.detach(), accuracy, reference))
    return loss, stats


# ---- Metrics, snapshot safety and learning rate
def _report(
    stats: Tensor, stage: str, step: int, rank: int, log: bool, **extra: float
) -> None:
    """Average over ranks. Each microbatch represents eight tasks."""
    dist.all_reduce(stats)
    if rank == 0:
        keys = ["loss", "kl", "ce", "accuracy", "teacher_ce"]
        metrics = {f"{stage}/{k}": v for k, v in zip(keys, (stats / dist.get_world_size()).tolist())}
        metrics.update(extra)
        print(json.dumps({"step": step, **metrics}), flush=True)
        if log:
            swanlab.log(metrics, step=step)


def _snapshot(
    model: TabICL, head: Student, config: dict, args: argparse.Namespace, step: int, sha: str
) -> None:
    """Write a fresh, sklearn-loadable checkpoint without touching a previous run."""
    state = dict(config=config, state_dict=model.state_dict(),
                 selective=dict(mode=args.selective_mode, k=args.active_rows, step=step, teacher_sha256=sha))
    if head.reader is not None:
        state["reader"] = dict(config=head.reader.config, state_dict=head.reader.state_dict())
    path = Path(args.checkpoint_dir) / f"step-{step}.ckpt"
    with path.open("xb") as fp:
        torch.save(state, fp)
    print(f"SAVED {path}", flush=True)


def _lr(args: argparse.Namespace, step: int) -> float:
    warmup = max(1, round(args.max_steps * args.warmup_proportion))
    if step <= warmup:
        return args.lr * step / warmup
    phase = (step - warmup) / (args.max_steps - warmup)
    return args.lr * (0.55 + 0.45 * math.cos(math.pi * phase))


@torch.no_grad()
def _validate(student: Student, batches: list, args: argparse.Namespace, rank: int, step: int) -> None:
    """Use the very same synthetic validation tasks and sample seeds at each milestone."""
    student.eval()
    stats = torch.zeros(5, device="cuda")
    for i, batch in enumerate(batches):
        stats += _objective(student, batch, args, seed=args.torch_seed + i)[1]
    _report(stats / len(batches), "valid", step, rank, args.wandb_log)
    student.train()


# ---- Training loop
def _train(args: argparse.Namespace, rank: int, world: int) -> None:
    torch.manual_seed(args.torch_seed + rank)
    path = Path(args.checkpoint_path)
    input_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    # For a new stage only load weights. Keep validating every cache file
    # against its original dense teacher, even when the student is initialized
    # from an earlier stage's inference snapshot.
    sha = ckpt.get("selective", {}).get("teacher_sha256", input_sha)
    model = TabICL(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.requires_grad_(False).eval()
    reader = None
    if args.selective_mode == "reader_mixer":
        if ckpt["config"]["dropout"] or not args.freeze_icl:
            raise ValueError("The regional mixer requires a frozen, deterministic backbone")
        reader = RegionalMixer(args.reader_width)
    elif args.selective_mode == "reader_router":
        if ckpt["config"]["dropout"] or not args.freeze_icl:
            raise ValueError("The context router requires a frozen, deterministic backbone")
        reader = ContextRouter(args.reader_width)
    elif args.selective_mode == "reader_fusion":
        if ckpt["config"]["dropout"] or not args.freeze_icl:
            raise ValueError("The evidence readout requires a frozen, deterministic backbone")
        reader = EvidenceFusion(args.reader_width)
    elif args.selective_mode == "reader_features":
        if ckpt["config"]["dropout"] or not args.freeze_icl:
            raise ValueError("The metric reader assumes a frozen zero-dropout backbone")
        reader = FeatureReader(
            model.icl_predictor.decoder[0].in_features, model.max_classes,
            tuple(map(int, args.reader_depths.split(","))), limit=args.feature_limit, scope=args.reader_scope,
        )
    elif args.selective_mode in ("reader_all", "reader_delta", "reader_hybrid", "reader_geometry"):
        depths = tuple(map(int, args.reader_depths.split(",")))
        reader = ResidualReader(
            model.icl_predictor.decoder[0].in_features, depths, width=args.reader_width,
            hybrid=args.selective_mode == "reader_hybrid",
            geometry=args.selective_mode == "reader_geometry",
            scope=args.reader_scope,
            dynamic=args.reader_dynamic,
            guidance=args.reader_guidance,
            alignment=args.reader_alignment,
        )
    if "reader" in ckpt:
        if (reader is None or ckpt["reader"]["config"] != reader.config
                or (args.selective_mode in ("reader_router", "reader_mixer")
                    and ckpt["selective"]["mode"] != args.selective_mode)):
            raise ValueError("Reader architecture changed between training stages")
        reader.load_state_dict(ckpt["reader"]["state_dict"])
    if args.freeze_icl and reader is None:
        raise ValueError("Freezing ICL requires a trainable reader")
    model.icl_predictor.requires_grad_(not args.freeze_icl)
    head = Student(model.icl_predictor, args.selective_mode, reader, model).cuda().train()
    student = DDP(head, device_ids=[torch.cuda.current_device()], gradient_as_bucket_view=True)
    groups = []
    if not args.freeze_icl:
        groups.append(dict(params=head.predictor.parameters(), lr_factor=1.0))
    if head.reader is not None:
        groups.append(dict(params=head.reader.parameters(), lr_factor=args.reader_lr / args.lr))
    optimizer = torch.optim.AdamW(
        groups, lr=args.lr, betas=(args.beta1, args.beta2), weight_decay=args.weight_decay, fused=True
    )
    if rank == 0:
        config = dict(**vars(args), teacher_sha256=sha, input_sha256=input_sha, world_size=world)
        with (Path(args.checkpoint_dir) / "experiment.json").open("x") as fp:
            json.dump(config, fp, indent=2, default=str)
        if args.wandb_log:
            session = swanlab.init(
                log_dir=args.wandb_dir, project=args.wandb_project, name=args.wandb_name,
                config=config, mode=args.wandb_mode,
            )
            with (Path(args.checkpoint_dir) / "wand_id.txt").open("x") as fp:
                fp.write(session.id)
    stream = _micros(args, "train", sha, rank, world)
    val_stream = _micros(args, "val", sha, rank, world)
    validation = [_batch(next(val_stream), args.active_rows, 100_000 + 64 * i + rank * 8)
                  for i in range(args.val_steps)]
    _validate(head, validation, args, rank, 0)
    dist.barrier()
    start = time.perf_counter()
    stats = torch.zeros(5, device="cuda")
    window = 0
    budgets = list(map(int, args.active_schedule.split(","))) if args.active_schedule else [args.active_rows]
    for step in range(1, args.max_steps + 1):
        seed = args.torch_seed + step * args.batch_size + rank * args.micro_batch_size
        # Rotate independent budgets across ranks. Each schedule position sees
        # every worker and both halves of a 16-table group.
        budget = budgets[(step - 1 + rank) % len(budgets)]
        batch = _batch(next(stream), budget, seed)
        lr = _lr(args, step)
        for group in optimizer.param_groups:
            group["lr"] = lr * group["lr_factor"]
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = _objective(student, batch, args, seed)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(student.parameters(), args.gradient_clipping, error_if_nonfinite=True)
        optimizer.step()
        stats += metrics
        window += 1
        if step == 1 or step % 10 == 0 or step == args.max_steps:
            _report(stats / window, "train", step, rank, args.wandb_log, lr=lr, grad_norm=float(norm),
                    elapsed=time.perf_counter() - start, peak_gb=torch.cuda.max_memory_allocated() / 1e9)
            stats.zero_()
            window = 0
        if step % args.save_perm_every == 0 or step == args.max_steps:
            _validate(head, validation, args, rank, step)
            if rank == 0:
                _snapshot(model, head, ckpt["config"], args, step, sha)
            dist.barrier()
    if rank == 0:
        if args.wandb_log:
            swanlab.finish()
        print(f"DONE {args.max_steps} steps in {time.perf_counter() - start:.1f} seconds", flush=True)


def main() -> None:
    """Validate the GP16 recipe and use a new directory even for a tiny pilot."""
    args = build_selective_parser().parse_args()
    if args.active_schedule and min(map(int, args.active_schedule.split(","))) <= 0:
        raise ValueError("All scheduled support budgets must be positive")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if not (args.batch_size == world * args.micro_batch_size and args.micro_batch_size == 8
            and args.batch_size_per_gp == 16 and args.batch_size_per_gp % args.micro_batch_size == 0):
        raise ValueError("GP16 cache requires exactly eight tables per rank")
    if not (args.amp and args.dtype == "bfloat16" and args.only_load_model and args.checkpoint_path
            and args.checkpoint_dir and 0 <= args.teacher_weight <= 1 and args.teacher_temp > 0
            and min(args.val_steps, args.max_steps, args.save_perm_every, args.active_rows) > 0
            and args.first_shard >= 0 and args.lr > 0 and 0 <= args.warmup_proportion <= 1):
        raise ValueError("Incompatible selective training recipe")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        if not rank:
            Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=False)
        dist.barrier()
        _train(args, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
