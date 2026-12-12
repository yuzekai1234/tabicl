"""Benchmark inference stages on A800. Inputs are already transformed GPU tensors.

Usage from the deployment on one or more GPUs in tabicl:
    GPUS=0,1,2,3,4,5,6,7 bash scripts/benchmark_selective.sh bench_v1 /path/to/step-2048.ckpt \
        --rows 4096 16384 65536 --features 10 50 --queries 1 256 --k 512 --repeats 5

Each shape has its own warmup. Timed calls synchronize the GPU. The official
forward, its KV and representation caches, and the reader all share weights
and inputs here, so use a frozen-base reader checkpoint. Random data is for
timing and cache parity only. These timings exclude sklearn preprocessing,
checkpoint loading, data generation, host transfers and model construction.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import time
import traceback
from typing import Callable

import torch
from torch import Tensor

from eval_selective import OFFICIAL, RESULTS
from tabicl._model._reader import ResidualReader
from tabicl._model._selective import RowMemory, predict_rows
from tabicl._model._selective_cache import SelectiveCache, storage_bytes
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL


# ---- Device timing and paired inputs
def _timed(fn: Callable) -> tuple[object, float, float]:
    """Return output, synchronized wall time in milliseconds and incremental peak MiB."""
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - t0)
    peak = (torch.cuda.max_memory_allocated() - before) / 2**20
    return out, ms, peak


def _load(path: Path) -> tuple[TabICL, ResidualReader, str]:
    state = torch.load(path, weights_only=True, map_location="cpu")
    dense = torch.load(OFFICIAL, weights_only=True, map_location="cpu")
    if state["config"] != dense["config"] or any(
        not torch.equal(w, state["state_dict"][name]) for name, w in dense["state_dict"].items()
    ):
        raise ValueError("This systems comparison expects a frozen official base")
    model = TabICL(**state["config"])
    model.load_state_dict(state["state_dict"])
    reader = ResidualReader(**state["reader"]["config"])
    reader.load_state_dict(state["reader"]["state_dict"])
    return model.cuda().eval(), reader.cuda().eval(), state["selective"]["mode"]


class Bench:
    """One shape and one estimator view. Cached variants include a separately timed support pass."""

    def __init__(
        self,
        model: TabICL,
        reader: ResidualReader,
        mode: str,
        config: InferenceConfig,
        shape: tuple[int, int, int],
        k: int,
    ):
        self.model, self.reader, self.mode = model, reader, mode
        self.cfg = config
        n, d, q = shape
        self.k = k
        generator = torch.Generator(device="cuda").manual_seed(104 + n + d)
        self.x = torch.randn(n + q, d, device="cuda", generator=generator)
        self.y = (self.x[:n, 0] * self.x[:n, 1] > 0).float()
        self.train, self.query = self.x[:n], self.x[n:]

    def _cold(self, method: str) -> Tensor:
        if method == "dense":
            return self.model(self.x[None], self.y[None], inference_config=self.cfg)[0].float()
        m = RowMemory.encode(self.model, self.x, self.y, self.cfg, 2)
        with torch.autocast("cuda", enabled=self.cfg.ICL_CONFIG.use_amp):
            return predict_rows(self.model.icl_predictor, m, method, self.k, 93, reader=self.reader)

    def _index(self, mode: str) -> tuple[Callable, float]:
        if mode == "reader_cache":
            cache = SelectiveCache.prefill(
                self.model, self.reader, self.train, self.y, self.cfg, self.k, 93, self.mode == "reader_delta"
            )
            return lambda: cache.logits(self.model, self.reader, self.query, self.cfg), cache.storage_bytes / 2**20
        self.model.forward_with_cache(
            X_train=self.train[None], y_train=self.y[None], store_cache=True, cache_mode=mode,
            inference_config=self.cfg,
        )
        dense = self.model._cache
        entries = [*dense.col_cache.kv.values(), *dense.icl_cache.kv.values()]
        size = storage_bytes(entries, dense.row_repr) / 2**20

        def run() -> Tensor:
            return self.model.forward_with_cache(
                X_test=self.query[None], use_cache=True, store_cache=False, return_logits=True,
                cache_mode=mode, inference_config=self.cfg,
            )[0].float()

        return run, size

    def measure(self, method: str) -> tuple[Tensor, dict]:
        """Measure a cold call or a fresh prefill and one subsequent cached call."""
        self.model.clear_cache()
        prefill, peak_pre, retained = 0., 0., 0.
        if method in ("kv", "repr", "reader_cache"):
            (run, retained), prefill, peak_pre = _timed(lambda: self._index(method))
            logits, elapsed, peak = _timed(run)
        else:
            logits, elapsed, peak = _timed(lambda: self._cold(method))
        self.model.clear_cache()
        if not torch.isfinite(logits).all() or logits.shape != (len(self.query), 2):
            raise ValueError(f"Invalid prediction for {method}")
        return logits, dict(prefill_ms=prefill, call_ms=elapsed, combined_ms=prefill + elapsed,
                            peak_pre_mib=peak_pre, peak_call_mib=peak, cache_mib=retained)


# ---- Sharded experiment
@torch.no_grad()
def main() -> None:
    """Warm up each method, interleave runs, and retain raw timings and any errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[4096, 16384, 32768, 65536])
    parser.add_argument("--features", type=int, nargs="+", default=[10, 50])
    parser.add_argument("--queries", type=int, nargs="+", default=[1, 256])
    parser.add_argument("--k", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if (not args.name or Path(args.name).name != args.name or args.name in (".", "..")
            or not 0 <= args.shard < args.shards or min(args.features) < 2 or min(args.rows) < args.k
            or min([args.warmup, args.repeats, args.k, *args.queries]) < 1):
        parser.error("Invalid benchmark configuration")
    model, reader, mode = _load(args.ckpt)
    cfg = InferenceConfig()
    cfg.update_from_dict({name: dict(device=torch.device("cuda:0"), use_amp=args.amp, use_fa3=False, offload=False)
                          for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})
    out = RESULTS / args.name
    out.mkdir(parents=True, exist_ok=True)
    info = dict(args=vars(args), sha256=hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
                device=torch.cuda.get_device_name(), torch=torch.__version__, reader=reader.config, mode=mode)
    path = out / f"bench_{args.shard:02d}.csv"
    with path.with_suffix(".json").open("x") as fp:
        json.dump(info, fp, indent=2, default=str)
    methods = ["dense", "shared", mode, "kv", "repr", "reader_cache"]
    columns = ["n", "d", "q", "k", "amp", "rep", "method", "prefill_ms", "call_ms", "combined_ms",
               "peak_pre_mib", "peak_call_mib", "cache_mib", "max_prob_diff", "error"]
    rng = random.Random(734)
    # Keep all query sizes of one (N,D) pair on the same device.
    shapes = [(n, d) for n in args.rows for d in args.features]
    with path.open("x") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        for n, d in shapes[args.shard::args.shards]:
            for q in args.queries:
                bench = Bench(model, reader, mode, cfg, (n, d, q), args.k)
                outputs = {}
                failed = set()
                for rep in range(-args.warmup, args.repeats):
                    order = methods.copy()
                    if rep >= 0:
                        rng.shuffle(order)
                    for method in order:
                        if method in failed:
                            continue
                        meta = dict(n=n, d=d, q=q, k=args.k, amp=args.amp, rep=rep, method=method)
                        try:
                            logits, stats = bench.measure(method)
                            prob = (logits / 0.9).softmax(-1)
                            baseline = {"kv": "dense", "repr": "dense", "reader_cache": mode}.get(method, method)
                            if baseline == method and method not in outputs:
                                outputs[method] = prob
                            diff = (outputs[baseline] - prob).abs().max().item()
                            if rep >= 0:
                                writer.writerow(dict(**meta, **stats, max_prob_diff=diff))
                        except Exception as exc:
                            traceback.print_exc()
                            writer.writerow(dict(**meta, error=f"{type(exc).__name__}: {exc}"[:320]))
                            failed.add(method)
                            model.clear_cache()
                            torch.cuda.empty_cache()
                        fp.flush()
                print(f"shape={n},{d},{q} failed={sorted(failed)}", flush=True)
    print(f"DONE shard={args.shard}", flush=True)


if __name__ == "__main__":
    main()
