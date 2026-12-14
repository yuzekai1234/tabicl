"""Build immutable, frozen row-memory shards on A800-80G-8.

Run `GPUS=0,1,2,3,4,5,6,7 bash scripts/cache_selective.sh rows_v1 0 512`
from the deployed project root with the tabicl Conda environment. Each file
encodes one original 64-table GP16 prior batch. The teacher and students see
identical stored row representations. No dataset is generated or deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from tabicl._model.tabicl import TabICL
from tabicl.prior._genload import LoadPriorDataset


# ---- Server layout
ROOT = Path("/data/yzk/tableicl")
SOURCE = ROOT / "prior"
CHECKPOINT = ROOT / "checkpoints/official/tabicl-classifier-v2-20260212.ckpt"
DESTINATION = ROOT / "graph_enc"
SOURCE_NAMES = {"train": "clf_stage1_10k_gp16_graphs", "val": "clf_stage1_val_gp16_graphs"}
FILE_BATCH = 64
GROUP = 16
MICRO = 8


def _load() -> tuple[TabICL, str]:
    """Keep dropout disabled. Explicitly use the batched pretraining path."""
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["dropout"] or config["max_classes"] != 10:
        raise ValueError("Expected the official deterministic classification encoder")
    model = TabICL(**config)
    model.load_state_dict(state["state_dict"])
    return model.cuda().train().requires_grad_(False), hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()


# ---- Frozen support-only encoder and teacher
@torch.no_grad()
def _encode(model: TabICL, prior: LoadPriorDataset, precision: str) -> dict:
    """Trim exactly as in Trainer.run_micro_batch, including v2's ignore_d=True."""
    x, y, d, lengths, splits = [t.to_padded_tensor(0.0) if t.is_nested else t for t in next(prior)]
    if not (len(x) == MICRO and lengths.unique().numel() == splits.unique().numel() == 1):
        raise ValueError("Ragged microbatch or group boundary mismatch")
    t, n = int(lengths[0]), int(splits[0])
    if not 0 < n < t:
        raise ValueError("Invalid support size")
    x = x[:, :t, : int(d.max())].float().cuda()
    y = y[:, :t].long()
    y_train = y[:, :n].float().cuda()
    # The frozen *encoder* is sensitive to BF16 on this prior. Never infer
    # compute precision from the storage dtype of the row embeddings.
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=precision == "bf16"):
        # Bound peak column and row attention memory on the longer Stage 2
        # priors, retaining the original feature padding for each microbatch.
        chunk = max(1, min(MICRO, 8192 // t))
        states, targets = [], []
        for part, labels in zip(x.split(chunk), y_train.split(chunk)):
            col = model.col_embedder(part, y_train=labels, d=None, embed_with_test=False)
            h = model.row_interactor(col, d=None)
            del col
            h = h.bfloat16() if precision == "bf16" else h.half()
            # Store pre-label rows so students can learn the label projection.
            teacher = model.icl_predictor._icl_predictions(h.float(), labels)[:, n:].float().contiguous()
            states.append(h)
            targets.append(teacher)
        rows, teacher = torch.cat(states), torch.cat(targets)
    if not torch.isfinite(rows).all() or not torch.isfinite(teacher).all():
        raise ValueError("Non-finite teacher targets")
    return {"rows": rows.cpu(), "y": y.clone(), "n": n, "teacher": teacher.cpu()}


def _write_split(
    model: TabICL, sha: str, output: Path, split: str, start: int, count: int, precision: str, source_name: str
) -> None:
    """Each worker owns disjoint file IDs. No writer replaces a previous file."""
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    source = SOURCE / source_name / split if source_name else SOURCE / SOURCE_NAMES[split]
    prior = LoadPriorDataset(
        data_dir=source, batch_size=MICRO, ddp_world_size=world, ddp_rank=rank,
        start_from=start, timeout=0, delete_after_load=False,
    )
    if prior.metadata["batch_size"] != FILE_BATCH or prior.metadata["batch_size_per_gp"] != GROUP:
        raise ValueError("Expected batch 64 and group size 16")
    out = output / split
    out.mkdir(exist_ok=True)
    if rank == 0:
        with (out / f"source_{start:06d}.json").open("x") as fp:
            json.dump(dict(source=str(source), checkpoint=str(CHECKPOINT), sha256=sha, start=start, count=count,
                           batch=FILE_BATCH, micro=MICRO, group=GROUP, precision=precision,
                           dtype="bfloat16" if precision == "bf16" else "float16"), fp, indent=2)
    t0 = time.perf_counter()
    for step, idx in enumerate(range(start + rank, start + count, world), 1):
        if prior.current_idx != idx or prior.buffer_size:
            raise RuntimeError("Unexpected prior grouping")
        micros = [_encode(model, prior, precision) for _ in range(FILE_BATCH // MICRO)]
        path = out / f"batch_{idx:06d}.pt"
        with path.open("xb") as fp:
            torch.save(dict(source=str(source), file=idx, sha256=sha, precision=precision, micros=micros), fp)
        if step == 1 or step % 8 == 0:
            elapsed = time.perf_counter() - t0
            print(f"rank={rank} {split} file={idx} files={step} elapsed={elapsed:.1f} s/file={elapsed/step:.2f}",
                  flush=True)
    print(f"DONE rank={rank} {split}", flush=True)


def main() -> None:
    """Read only contiguous, pre-existing prior files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--file_start", dest="start", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--val_count", type=int, default=0)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--source_name", default="", help="Alternative rars_ prior containing train/val subdirectories")
    args = parser.parse_args()
    if args.source_name and (not args.source_name.startswith("rars_") or Path(args.source_name).name != args.source_name):
        parser.error("Expected a single rars_ prior directory")
    if (min(args.start, args.val_count) < 0 or args.count < 1 or args.start + args.count > 10000
            or args.val_count > 50 or not args.name.startswith("rars_") or Path(args.name).name != args.name):
        parser.error("Expected a valid prior range and rars_ prefixed single directory name")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(42)
    model, sha = _load()
    out = DESTINATION / args.name
    if args.start:
        with (out / "train/source_000000.json").open() as fp:
            reference = json.load(fp)
        if reference["sha256"] != sha or reference.get("precision", "bf16") != args.precision:
            raise ValueError("Cannot mix teacher checkpoints or compute precisions within a row cache")
        source = SOURCE / args.source_name / "train" if args.source_name else SOURCE / SOURCE_NAMES["train"]
        if Path(reference["source"]) != source:
            raise ValueError("Cannot mix priors in a cache")
    if args.val_count:
        _write_split(model, sha, out, "val", 0, args.val_count, args.precision, args.source_name)
    _write_split(model, sha, out, "train", args.start, args.count, args.precision, args.source_name)


if __name__ == "__main__":
    main()
