"""Measure graph and allocator lifetimes in identical support-only histogram fits.

    RUNNER=study_selective_pools GPUS=0 bash scripts/study_selective.sh a245_pools
    python scripts/study_selective_pools.py --name a245_pools --summary pools_245

Run on one A800. Warm up before measuring each lifecycle, record tensors
allocated separately from memory reserved and private-pool segments. This
is a diagnostic with synchronization and explicit Python collection, not
throughput evidence. Does not mutate any model parameters or checkpoints.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
from pathlib import Path
import re
import time
from unittest.mock import patch
import weakref

import pandas as pd
import torch

from tabicl._model import _anchor_graph as tree


ROOT = Path("/data/yzk/tabicl")
RESULTS = ROOT / "results/selective"
LOGS = ROOT / "logs/selective"
MODES = ("capture", "collect", "empty", "reset", "eager", "inference")
MIB = 2**20


# ---- Inspect segment owners without keeping references to device tensors
def _measure() -> dict:
    torch.cuda.synchronize()
    blocks = torch.cuda.memory_snapshot()
    private = [block for block in blocks if tuple(block.get("segment_pool_id", (0, 0))) != (0, 0)]
    return dict(
        allocated=torch.cuda.memory_allocated() / MIB,
        reserved=torch.cuda.memory_reserved() / MIB,
        segments=len(blocks), private_segments=len(private),
        private=sum(block["total_size"] for block in private) / MIB,
        active_private=sum(block["active_size"] for block in private) / MIB,
        free=torch.cuda.mem_get_info()[0] / MIB,
    )


def _digest(model) -> str:
    h = hashlib.sha256()
    for value in model.tensors():
        h.update(value.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _exercise(x: torch.Tensor, y: torch.Tensor, mode: str, fits: int) -> list[dict]:
    original = torch.cuda.CUDAGraph
    watchers, retained = [], []

    def make():
        obj = original()
        try:
            watchers.append(weakref.ref(obj))
        except TypeError:
            # Some pybind objects expose reset() but no weak references.
            watchers.append(None)
        if mode == "reset":
            retained.append(obj)
        return obj

    def record(label: str, step: int, signature: str, elapsed: float = 0.) -> dict:
        return dict(mode=mode, label=label, step=step, tree_hash=signature, elapsed=elapsed,
                    graphs=-1 if None in watchers else sum(ref() is not None for ref in watchers), **_measure())

    data = []
    with patch.object(torch.cuda, "CUDAGraph", make), (
        torch.inference_mode() if mode == "inference" else nullcontext()
    ):
        for i in range(-1, fits):
            t = time.perf_counter()
            model = tree.fit_graph(
                x, y, 4, 59, (4, 12, 32), 8, 128, 16, 16384, 3., .3, capture=mode != "eager", stable=True,
            )
            torch.cuda.synchronize()
            if retained:
                retained.pop().reset()
            signature = _digest(model)
            del model
            if mode == "collect" or i == -1:
                gc.collect()
            if mode == "empty" or i == -1:
                torch.cuda.empty_cache()
            data.append(record("sample", i, signature, time.perf_counter() - t))
            if data[-1]["free"] < 8192:
                raise RuntimeError("Stop before device exhaustion")
        gc.collect()
        data.append(record("gc", fits, signature))
        torch.cuda.empty_cache()
        data.append(record("release", fits, signature))
    return data


# ---- No data or graph storage leaves the process.
def _run(name: str, fits: int) -> None:
    root = RESULTS / name
    root.mkdir(exist_ok=False)
    device = torch.device("cuda:0")
    rng = torch.Generator(device=device).manual_seed(247)
    x = torch.randn(18000, 19, device=device, generator=rng)
    y = torch.randint(4, (len(x),), device=device, generator=rng)
    paths = [Path(__file__), Path(tree.__file__), Path(tree.__file__).with_name("_anchor_boost.py")]
    meta = dict(torch=torch.__version__, fits=fits, modes=MODES, device=torch.cuda.get_device_name(),
                hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (root / "config.json").write_text(json.dumps(meta, indent=2))
    for mode in MODES:
        values = _exercise(x, y, mode, fits)
        pd.DataFrame(values).to_csv(root / f"{mode}.csv", index=False, mode="x")
        print(mode, values[-3], flush=True)


def _report(name: str, summary: str) -> None:
    if (LOGS / name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete memory run")
    root = RESULTS / name
    cfg = json.loads((root / "config.json").read_text())
    tables, out = [], []
    for mode in MODES:
        df = pd.read_csv(root / f"{mode}.csv")
        if (len(df) != cfg["fits"] + 3 or not df["mode"].eq(mode).all() or not df.label.iloc[-1] == "release"):
            raise ValueError("Invalid repetition count")
        a, b = df.iloc[0], df.iloc[-3]
        row = dict(mode=mode, fits=cfg["fits"], live=b.graphs, private_segments=b.private_segments)
        for k in ("allocated", "reserved", "private", "active_private", "free"):
            row[k] = b[k] - a[k]
            row[k + "_gc"] = df.iloc[-2][k] - a[k]
            row[k + "_release"] = df.iloc[-1][k] - a[k]
        tables.append(df)
        out.append(row)
    details = pd.concat(tables, ignore_index=True)
    if details.tree_hash.nunique() != 1:
        raise ValueError("Tree changed during the memory comparison")
    dst = RESULTS / summary
    dst.mkdir(exist_ok=False)
    pd.DataFrame(out).to_csv(dst / "summary.csv", index=False, mode="x")
    details.to_csv(dst / "tables.csv", index=False, mode="x")
    print("Checked", len(details), "allocator snapshots")


def main() -> None:
    """Probe one GPU's allocator with a known graph size."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--fits", type=int, default=24)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in (args.name, args.summary or args.name))
            or not 4 <= args.fits <= 64 or args.shards != 1 or args.shard):
        p.error("Use a fresh study name, one shard and 4-64 iterations")
    if args.summary:
        _report(args.name, args.summary)
    else:
        _run(args.name, args.fits)


if __name__ == "__main__":
    main()
