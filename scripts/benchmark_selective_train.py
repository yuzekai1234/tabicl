"""Measure single-GPU forward plus backward costs for synthetic training shapes.

Example in tabicl on A800-80G-8, one independent shape per GPU:
    TRAIN_BENCH=1 GPUS=0,1,2,3,4,5,6,7 bash scripts/benchmark_selective.sh timing01 /path/to/reader.ckpt \
        --rows 1024 4096 8192 16384 --features 10 50 --k 512 --repeats 5

Controlled compute experiment. No optimizer update, new model, data or checkpoint
is saved. The microbatch size is one synthetic table as in train_v2_clf_stage2.sh.
Dense and residual paths use the same original weights and generate gradients
through every stage. Head-only paths exclude row encoding. The separate distill
path freezes the teacher and includes KL and CE after the teacher cache is built.
Times exclude data I/O, optimizer work and distributed communication.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
import random
import time
import traceback
from typing import Callable
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from benchmark_selective import _load
from eval_selective import RESULTS
from tabicl._model._reader import ResidualReader
from tabicl._model._selective import stratified_indices
from tabicl._model.tabicl import TabICL


# ---- Synchronized step cost
def _clock() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def _measure(fn: Callable[[], Tensor], backprop: bool) -> dict:
    start = _clock()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    middle = _clock()
    if backprop:
        out.backward()
    end = _clock()
    peak = torch.cuda.max_memory_allocated()
    if not torch.isfinite(out.detach()).all():
        raise ValueError("Non-finite benchmark result")
    return dict(forward_ms=1000 * (middle - start), backward_ms=1000 * (end - middle),
                total_ms=1000 * (end - start), extra_mib=(peak - before) / 2**20,
                peak_mib=peak / 2**20, loss=float(out.detach()) if backprop else None)


class Workload:
    """One fixed synthetic training task and a matching dense teacher."""

    def __init__(self, model: TabICL, reader: ResidualReader, n: int, d: int, k: int, q: int, bf16: bool):
        self.model, self.reader = model, reader
        self.n, self.k, self.bf16 = n, k, bf16
        gen = torch.Generator(device="cuda").manual_seed(781 + n + d)
        self.x = torch.randn(1, n + q, d, device="cuda", generator=gen)
        labels = (self.x[:, :, 0] * self.x[:, :, 1] > 0).long()
        self.y, self.target = labels[:, :n], labels[:, n:]
        self.ids = stratified_indices(self.y[0], k, 93)[None]
        with torch.no_grad():
            self.rows = self._encode().half()
            self.teacher = model.icl_predictor(self.rows.float(), self.y.float()).float().contiguous()

    def _encode(self) -> Tensor:
        cols = self.model.col_embedder(self.x, y_train=self.y.float(), embed_with_test=False)
        return self.model.row_interactor(cols)

    @torch.no_grad()
    def _teacher(self) -> Tensor:
        """Same full FP32 encoder, FP16 row storage and FP32 logits as cache_selective.py."""
        rows = self._encode().half()
        return self.model.icl_predictor(rows.float(), self.y.float()).float()

    def _objective(self, method: str) -> Tensor:
        n = self.n
        with torch.autocast("cuda", enabled=self.bf16, dtype=torch.bfloat16):
            rows = self._encode() if method in ("dense", "selective") else self.rows.float()
            predictor = self.model.icl_predictor
            if method in ("dense", "dense_head"):
                logits = predictor(rows, self.y.float())
            else:
                keys, queries = rows[:, :n], rows[:, n:]
                support = keys + predictor.y_encoder(self.y.float())
                logits = self.reader(predictor, support, keys, queries, self.ids, raw=self.x)
        logits = logits.float()
        ce = F.cross_entropy(logits.flatten(0, 1), self.target.flatten())
        if method == "distill":
            kl = F.kl_div(logits.log_softmax(-1), self.teacher.softmax(-1), reduction="none").sum(-1).mean()
            return 0.9 * kl + 0.1 * ce
        return ce

    def measure(self, method: str) -> dict:
        """Reset gradients before timing. Validate the relevant gradients after timing."""
        self.model.zero_grad(set_to_none=True)
        self.reader.zero_grad(set_to_none=True)
        self.model.requires_grad_(method in ("dense", "selective"))
        self.model.icl_predictor.requires_grad_(method not in ("distill", "teacher"))
        if method == "teacher":
            return _measure(self._teacher, False)
        stats = _measure(lambda: self._objective(method), True)
        modules = []
        if method in ("dense", "selective"):
            modules.extend((self.model.col_embedder, self.model.row_interactor))
        if method != "distill":
            modules.append(self.model.icl_predictor)
        if method in ("selective", "selective_head", "distill"):
            modules.append(self.reader)
        for module in modules:
            params = [p.grad for p in module.parameters() if p.grad is not None]
            if not params or not torch.isfinite(torch.stack(torch._foreach_norm(params))).all():
                raise ValueError(f"Missing or non-finite gradient in {type(module).__name__}")
        return stats


# ---- Per-shape, paired timings
def main() -> None:
    """Interleave comparisons, retaining failed measurements and run metadata."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--ckpt", required=True, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--rows", type=int, nargs="+", default=[1024, 4096, 8192, 16384])
    p.add_argument("--features", type=int, nargs="+", default=[10, 50])
    p.add_argument("--k", type=int, default=512)
    p.add_argument("--q", type=int, default=0, help="0 uses Q=N/4 for an 80 percent support fraction.")
    p.add_argument("--bf16", action="store_true", help="Change student compute only, for timing, not quality.")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    if (not args.name or Path(args.name).name != args.name or args.name in (".", "..")
            or min(args.k, args.repeats, args.warmup) < 1 or args.q < 0 or min(args.rows) <= args.k
            or min(args.features) < 2 or not 0 <= args.shard < args.shards):
        p.error("Invalid shape, run name or shard")
    dest = RESULTS / args.name
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"train_{args.shard:02d}.csv"
    model, reader, mode = _load(args.ckpt)
    if mode != "reader_delta":
        raise ValueError("Use a frozen-backbone residual reader checkpoint")
    model.train()
    reader.train()
    metadata = dict(args=vars(args), sha256=hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
                    device=torch.cuda.get_device_name(), torch=torch.__version__, reader=reader.config)
    with path.with_suffix(".json").open("x") as fp:
        json.dump(metadata, fp, default=str, indent=2)
    shapes = sorted(itertools.product(args.rows, args.features), key=lambda shape: -shape[0] * shape[1])
    fields = ["n", "d", "k", "q", "bf16", "method", "rep", "forward_ms", "backward_ms", "total_ms",
              "extra_mib", "peak_mib", "loss", "error"]
    order = random.Random(713)
    with path.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for n, d in shapes[args.shard::args.shards]:
            q = args.q or max(1, n // 4)
            task = Workload(model, reader, n, d, args.k, q, args.bf16)
            failed = set()
            methods = ["dense", "selective", "dense_head", "selective_head", "distill", "teacher"]
            for rep in range(-args.warmup, args.repeats):
                order.shuffle(methods)
                for method in methods:
                    if method in failed:
                        continue
                    record = dict(n=n, d=d, k=args.k, q=q, method=method, rep=rep, bf16=args.bf16)
                    try:
                        measure = task.measure(method)
                        if rep >= 0:
                            writer.writerow(dict(**record, **measure))
                    except Exception as exc:
                        traceback.print_exc()
                        failed.add(method)
                        writer.writerow(dict(**record, error=f"{type(exc).__name__}: {exc}"[:300]))
                        model.zero_grad(set_to_none=True)
                        reader.zero_grad(set_to_none=True)
                        gc.collect()
                        torch.cuda.empty_cache()
                    fp.flush()
            print(n, d, "failed", sorted(failed), flush=True)
            del task
    print("DONE", args.shard, flush=True)


if __name__ == "__main__":
    main()
