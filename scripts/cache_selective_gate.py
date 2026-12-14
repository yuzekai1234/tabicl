"""Prepare synthetic training pairs for a bounded posterior write.

    GPUS=0 bash scripts/cache_selective_gate.sh a176_smoke 1 1
    GPUS=0,1,2,3,4,5,6,7 bash scripts/cache_selective_gate.sh a176_gate 128 8

Use previously frozen long GP16 teacher episodes and reload their original
raw features. Recreate the actual K+Q input, omitted-bank address book and
class scores for every synthetic task. The teacher states and targets are
stored separately and never enter the student's forward inputs. A file
holds eight tasks with a common support size. Adjacent files share the
GP16 choice of budget.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

import torch
from torch import Tensor
from torch.nn import functional as F

from cache_selective import CHECKPOINT, DESTINATION, GROUP, MICRO, _load
from train_selective import _micros
from tabicl._model._anchor_equality import EqualRows, equality_group
from tabicl._model._anchor_groups import GroupScale, RankGroups
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_posterior import OmittedPrior, Pullback
from tabicl._model._tiled_context import tiled_rows
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL


# ---- Immutable inputs
TEACHERS = DESTINATION / "rars_long02_rows"
BUDGETS = (4, 2, 8)
STATES = 2
CLASSES = 10
DRIVER = Path(__file__).resolve()


def _extra(source: RankGroups, x: Tensor, k: int, width: int) -> Tensor:
    """Match the rank and repeated-key groups in the single-view estimator."""
    values = source.features(x, width, "axis")
    repeat = EqualRows.build(source.x, source.y, source.classes, source.seed)
    if repeat.repeated >= .01:
        counts = equality_group(repeat.counts(x))
        channels = [round(2 * i / (width - 1)) for i in range(width)] if width > 1 else [-1]
        matches = torch.stack([counts[:, -values.size(1):, j] for j in channels], -1)
        values = torch.cat((values, matches), 1)
    return GroupScale.fit(values, k).transform(values)


@torch.no_grad()
def _task(
    model: TabICL, config: InferenceConfig, raw: Tensor, labels: Tensor, divisor: int, seed: int,
    budget: str = "wide",
) -> dict[str, Tensor]:
    """Prepare one table. The label tensor ends at the support boundary."""
    n = len(labels)
    k = math.ceil(n / divisor)
    levels, y = labels.long().unique(sorted=True, return_inverse=True)
    c = max(2, len(levels))
    if c > CLASSES or raw.ndim != 2 or len(raw) <= n or n - k < 256:
        raise ValueError("Expected a long native-class support bank with queries")
    # Synthetic priors need not use contiguous class coordinates. Do not
    # change the native labels passed to the pretrained encoder and head.
    plan = AnchorPlan.build(raw[:n], y, c, k, seed, 4096, "guided", 2048)
    ids = plan.ids
    source = RankGroups.fit(raw[:n], y, c, ids, ids[:0], seed, pairs=False)
    target = torch.cat((raw[ids], raw[n:]))
    prior = OmittedPrior.fit(
        source.x, source.y, c, seed, budget, anchors=(target[:k], y[ids]), leave_one_out=True,
    )
    scores = prior.read(target, k)
    col = model.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    extras = _extra(source, target, k, width)
    h = tiled_rows(
        model, target[None], labels[ids][None].float(), config, "first", extra_groups=extras,
    )[0].half().contiguous()
    fit = Pullback.fit(h[:k], scores[:k])
    pred = (h.float() - fit.center) @ fit.read
    pad = CLASSES - c
    result = {
        "inputs": h,
        "ids": ids,
        "active": labels[ids].long(),
        "local": y[ids],
        "counts": F.pad(torch.bincount(y, minlength=c), (0, pad)),
        "size": y.new_tensor(c),
        "scores": F.pad(scores, (0, pad)),
        "predicted": F.pad(pred, (0, pad)),
        "write": F.pad(fit.write, (0, 0, 0, pad)),
    }
    return result


@torch.no_grad()
def _episode(
    model: TabICL, config: InferenceConfig, data: dict, index: int, split: str,
) -> dict:
    divisor = BUDGETS[(index // (GROUP // MICRO)) % len(BUDGETS)]
    start = (31_000_000 if split == "train" else 41_000_000) + index * MICRO
    raw, y, n = data["raw"].cuda(), data["y"].cuda(), data["n"]
    if len(raw) != MICRO or raw.shape[:2] != y.shape:
        raise ValueError("Expected complete synthetic microbatches")
    parts = [_task(model, config, raw[i], y[i, :n], divisor, start + i) for i in range(MICRO)]
    batch = {name: torch.stack([values[name] for values in parts]) for name in parts[0]}
    # Match active IDs after the first two blocks of the original full model.
    full = data["rows"][:, :n].cuda().float()
    predictor = model.icl_predictor
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = full + predictor.y_encoder(y[:, :n].float())
        for block in predictor.tf_icl.blocks[:STATES]:
            hidden = block(hidden, train_size=n)
    states = hidden.gather(1, batch["ids"][..., None].expand(-1, -1, hidden.size(-1)))
    batch.update(states=states.half(), target=y[:, n:], teacher=data["teacher"].cuda())
    valid = torch.stack([torch.isfinite(t).all() for t in batch.values() if t.is_floating_point()])
    if not valid.all() or not (batch["counts"].sum(1) == n).all():
        raise ValueError(f"Invalid synthetic inputs at {split}/{index}")
    if not torch.equal(batch["active"], y[:, :n].gather(1, batch["ids"])):
        raise ValueError("Mismatch between native ids and labels")
    return {name: value.cpu() for name, value in batch.items()}


# ---- Disjoint GPU workers with original file and micro identifiers
def _write(
    model: TabICL, sha: str, config: InferenceConfig, folder: Path, split: str, count: int,
    rank: int, world: int,
) -> None:
    args = argparse.Namespace(
        first_shard=0, row_cache=TEACHERS, micro_batch_size=MICRO, max_steps=count * 8 // world,
        val_steps=count * 8 // world, selective_mode="anchor_raw",
    )
    stream = _micros(args, split, sha, rank, world)
    start = time.monotonic()
    for file in range(rank, count, world):
        for micro in range(8):
            index = file * 8 + micro
            batch = _episode(model, config, next(stream), index, split)
            output = folder / split / f"episode_{index:06d}.pt"
            with output.open("xb") as fp:
                torch.save(dict(index=index, split=split, sha=sha, batch=batch), fp)
        # Unlike one fitted classifier, this process constructs thousands of
        # differently sized CUDA graphs. Release unused per-graph pools only
        # at file boundaries, never in an estimator or a timed prediction.
        del batch
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        print(json.dumps(dict(
            split=split, rank=rank, file=file, seconds=time.monotonic() - start,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            reserved_gb=torch.cuda.memory_reserved() / 1e9, used_gb=(total - free) / 1e9,
        )), flush=True)


def main() -> None:
    """Write only new cache files under the server graph_enc directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--train", type=int, required=True)
    parser.add_argument("--val", type=int, required=True)
    args = parser.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if (not re.fullmatch("rars_[a-zA-Z0-9_-]+", args.name)
            or not 0 < args.train <= 1024 or not 0 < args.val <= 16 or args.train % world or args.val % world):
        raise ValueError("Use positive disjoint GP16 file ranges divisible by the number of devices")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    model, sha = _load()
    model.eval()
    config = InferenceConfig()
    config.ROW_CONFIG.use_amp = True
    folder = DESTINATION / args.name
    if rank == 0:
        files = [DRIVER, DRIVER.with_suffix(".sh"), DRIVER.with_name("cache_selective.py"),
                 DRIVER.with_name("train_selective.py")]
        files += sorted((DRIVER.parents[1] / "src/tabicl/_model").glob("*.py"))
        metadata = dict(
            teacher=str(CHECKPOINT), sha=sha, source=str(TEACHERS), train=args.train, val=args.val, group=GROUP,
            micro=MICRO, divisors=BUDGETS, states=STATES, encoding="first", address="loo", version=1,
            hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        )
        with (folder / "config.json").open("x") as fp:
            json.dump(metadata, fp, indent=2)
    for split in ("val", "train"):
        _write(model, sha, config, folder, split, getattr(args, split), rank, world)


if __name__ == "__main__":
    main()
