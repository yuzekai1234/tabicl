"""Test how to bound allocator growth in repeated local histogram fits.

    RUNNER=study_selective_serial_pool GPUS=3 bash scripts/study_selective.sh a288_pool
    python scripts/study_selective_serial_pool.py --name a288_pool --summary serial_288

Each fit returns ordinary persistent tree tensors. Only the temporary
allocations inside the captured tree step share an allocator. Graphs are
never replayed out of order. Each capture/replay finishes before the next
one starts. A scoped proxy keeps this experiment outside the frozen model.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Iterator
from unittest.mock import patch

import pandas as pd
import torch

import study_selective_pools as baseline
from tabicl._model import _anchor_graph as tree


# The unowned ticket arm in a277_pool hit a CachingHostAllocator
# assertion at recapture on torch 2.13. Only reuse an explicitly owned
# pool. The failed run remains separate from the complete grid.
MODES = ("separate", "stream", "pin", "pin_stream", "cycle", "eager")
SHAPES = ("equal", "vary")
KEEP = 8


# ---- Only the isolated single-threaded benchmark may use this proxy
class _Adapter:
    def __init__(self, module, **items):
        self.__dict__.update(items)
        self.module = module

    def __getattr__(self, key: str):
        return getattr(self.module, key)


@contextmanager
def _pool(mode: str) -> Iterator[None]:
    stream = torch.cuda.Stream()
    ticket = torch.cuda.graph_pool_handle() if mode in ("pin", "pin_stream") else None
    keep = None
    if mode in ("pin", "pin_stream"):
        # Hold a live empty-work graph with a different data pointer.
        # Its scalar write is replayed once, before all actual histograms.
        keep = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            scalar = torch.zeros(1, device="cuda")
            scalar.add_(1)
            stream.synchronize()
            keep.capture_begin(pool=ticket)
            try:
                scalar.add_(1)
            finally:
                keep.capture_end()
            keep.replay()
            stream.synchronize()

    class _FitGraph(torch.cuda.CUDAGraph):
        def capture_begin(self) -> None:
            super().capture_begin(pool=ticket)

    shared = mode in ("stream", "pin_stream")
    local = _Adapter(torch.cuda, Stream=(lambda: stream) if shared else torch.cuda.Stream, CUDAGraph=_FitGraph)
    with patch.object(tree, "torch", _Adapter(torch, cuda=local)):
        yield
    if keep is not None:
        stream.synchronize()
        keep.reset()
        if float(scalar.item()) != 2.:
            raise ValueError("Unexpected activity on the pool owner")


def _series(x: torch.Tensor, y: torch.Tensor, mode: str, condition: str, n: int) -> list[dict]:
    store = []
    with _pool(mode):
        for i in range(-1, n):
            if i == 0:
                gc.collect()
                torch.cuda.empty_cache()
            j = i % 4 if condition == "vary" else 0
            # Vary width, tree seed and sample count. A recurring identical
            # shape exercises allocator reuse and a changing working set.
            a, b = x[:18000 - j * 3300, :19 - j * 3], y[:18000 - j * 3300]
            torch.cuda.synchronize()
            start = time.perf_counter()
            model = tree.fit_graph(a, b, 4, 59 + j, (4, 12, 32), 8, 128, 16, 16384, 3., .3,
                                   capture=mode != "eager", stable=True)
            torch.cuda.synchronize()
            latency = (time.perf_counter() - start) * 1000.
            signature = baseline._digest(model)
            del model
            if i < 0 or (mode == "cycle" and (i + 1) % KEEP == 0):
                torch.cuda.empty_cache()
            store.append(dict(mode=mode, shape=condition, step=i, rows=len(b), signature=signature,
                              latency_ms=latency, **baseline._measure()))
            if store[-1]["free"] < 8192:
                raise RuntimeError("Stop before device exhaustion")
    gc.collect()
    torch.cuda.empty_cache()
    return store


# ---- Inspect early vs late repeated fits only after the entire grid
def _run(name: str, n: int) -> None:
    root = baseline.RESULTS / name
    root.mkdir(exist_ok=False)
    files = [Path(i) for i in [__file__, tree.__file__, baseline.__file__]]
    files.append(files[1].with_name("_anchor_boost.py"))
    cfg = dict(modes=MODES, shapes=SHAPES, fits=n, device=torch.cuda.get_device_name(), torch=torch.__version__,
               hashes={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files})
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    generator = torch.Generator(device="cuda").manual_seed(247)
    x = torch.randn(18000, 19, device="cuda", generator=generator)
    y = torch.randint(4, (len(x),), device="cuda", generator=generator)
    for condition in SHAPES:
        for mode in MODES:
            values = _series(x, y, mode, condition, n)
            pd.DataFrame(values).to_csv(root / f"{condition}_{mode}.csv", index=False, mode="x")
            print(condition, mode, values[-1], flush=True)


def _verify(df: pd.DataFrame, runs: int) -> pd.DataFrame:
    if (set(zip(df["mode"], df["shape"])) != {(m, s) for m in MODES for s in SHAPES}
            or df.groupby("rows").signature.nunique().ne(1).any() or df.latency_ms.le(0).any()
            or df.isna().any().any() or df.duplicated(["step", "mode", "shape"]).any()):
        raise ValueError("Malformed series or non-equivalent weights")
    out = []
    for (shape, mode), group in df.groupby(["shape", "mode"]):
        g = group.sort_values("step")
        if list(g.step) != list(range(-1, runs)):
            raise ValueError("Incomplete series")
        row = dict(shape=shape, mode=mode, runs=runs, ms=g.latency_ms.iloc[1:].median())
        for k in ("allocated", "reserved", "private", "active_private"):
            row[k] = g[k].iloc[-1] - g[k].iloc[0]
            row[k + "_growth"] = g[k].iloc[-1] - g[k].iloc[KEEP]
            row[k + "_peak"] = g[k].max() - g[k].iloc[0]
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    """Measure serial captures on the current A800 process."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--fits", type=int, default=32)
    cfg = p.parse_args()
    if (not all(re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in (cfg.name, cfg.summary or cfg.name))
            or not 2 * KEEP <= cfg.fits <= 96 or cfg.fits % KEEP or cfg.shard or cfg.shards != 1):
        p.error("One device and a multiple of eight fits from 16 through 96 are required")
    if not cfg.summary:
        _run(cfg.name, cfg.fits)
        return
    if (baseline.LOGS / cfg.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete serial pool study")
    root = baseline.RESULTS / cfg.name
    runs = int(json.loads((root / "config.json").read_text())["fits"])
    df = pd.concat([pd.read_csv(p) for p in root.glob("*.csv")], ignore_index=True)
    summary = _verify(df, runs)
    dest = baseline.RESULTS / cfg.summary
    dest.mkdir(exist_ok=False)
    summary.to_csv(dest / "summary.csv", index=False, mode="x")
    df.to_csv(dest / "tables.csv", index=False, mode="x")
    print("Verified", len(df), "serial pool snapshots")


if __name__ == "__main__":
    main()
