"""Measure the first actual fit in new Python processes on the long development tasks.

    RUNNER=study_selective_cold GPUS=1,2,3 bash scripts/study_selective.sh a196_cold --repeats 2
    python scripts/study_selective_cold.py --name a196_cold --summary st196_cold

The timer starts after imports and loading the data, but before estimator creation,
CUDA context setup, model loading, preprocessing and JIT. Only the optional Triton
directory is private. OS caches, CUDA's own on-disk cache and GPU state outside
the process are not controlled. Use exactly the same data in the two processes
per point. No deliberate cache eviction, no overwriting files.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

import benchmark_selective_scale as scale
import eval_clf as bench
from _selective_splits import LONGDEV

# ---- A first call and repeated fresh fits in the same Python process
ROOT = Path("/data/yzk/tabicl")
LOGS, RESULTS = ROOT / "logs/selective", ROOT / "results/selective"
CACHE = ROOT / "_tmp_scripts/rars_triton"
GRID = {
    "official": "dense/1/0",
    "full": "t1_codes_first/1/0",
    "reader": "a1_sample_codeslooboth_4096_first/1/f25",
    "fused": "a1_sample_codesloofused_4096_first/1/f25",
}


def _worker(args: argparse.Namespace) -> None:
    args.suite, args.train_cap, args.query_cap = "longdev", 0, 0
    args.seed, args.target, args.ckpt = 42, 8192, scale.OFFICIAL
    task = {"dataset": args.dataset}
    split, x, y, query, truth, tr, te = next(scale._tables(args, task))
    point = GRID[args.mode]
    method, cfg = scale._resolve(args, point, len(y), "amp")
    seed = bench._seed(args.dataset, split, 17)
    key = scale._key("longdev", args.dataset, split, tr, te)
    first = int(not torch.cuda.is_initialized())
    token = f"{args.dataset}_{args.mode}_{args.session}"
    path = RESULTS / args.name / f"process_{token}.csv"
    writer = None
    with path.open("x", newline="") as fp:
        for rep in range(args.repeats + 1):
            gc.collect()
            start = time.perf_counter()
            model = scale._new(method, cfg, seed)
            model.fit(x, y)
            torch.cuda.synchronize()
            fit = time.perf_counter()
            p = model.predict_proba(query)
            torch.cuda.synchronize()
            stop = time.perf_counter()
            if (not np.isfinite(p).all() or not np.allclose(p.sum(1), 1., atol=2e-5) or (p < 0).any()):
                raise ValueError("Invalid probability")
            info = dict(
                dataset=args.dataset, mode=args.mode, session=args.session, rep=rep,
                process_uninitialized=first, row_key=key, n=len(y), q=len(query),
                fit_ms=(fit - start) * 1000, predict_ms=(stop - fit) * 1000, wall_ms=(stop - start) * 1000,
                prediction=hashlib.sha256(p.tobytes()).hexdigest(),
                **bench.metrics(truth, model.classes_, p, np.unique(np.concatenate((y, truth)))),
            )
            if writer is None:
                writer = csv.DictWriter(fp, fieldnames=list(info))
                writer.writeheader()
            writer.writerow(info)
            fp.flush()
            del model


# ---- One device per shard. Keep the two startup policies in separate processes.
def _study(args: argparse.Namespace) -> None:
    dst = RESULTS / args.name
    dst.mkdir(exist_ok=True)
    args.catalog = "a53_catalog"
    args.ckpt = scale.OFFICIAL
    tasks = sorted(LONGDEV)[args.shard::args.shards]
    meta = scale._fingerprint(args, [{"dataset": name} for name in tasks])
    meta["runner"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    meta["grid"] = GRID
    with (dst / f"grid_{args.shard:02d}.json").open("x") as fp:
        json.dump(meta, fp, indent=2, default=str)
    for name in tasks:
        rng = random.Random(bench._seed(name, 0, "startup"))
        caches = {}
        for mode in GRID:
            cache = CACHE / args.name / name / mode
            cache.mkdir(exist_ok=False, parents=True)
            caches[mode] = cache
        for session in ("fresh", "disk"):
            for mode in rng.sample(list(GRID), len(GRID)):
                env = dict(os.environ, TRITON_CACHE_DIR=str(caches[mode]))
                cmd = [
                    sys.executable, "-u", str(Path(__file__).resolve()), "--name", args.name, "--dataset", name,
                    "--mode", mode, "--session", session, "--repeats", str(args.repeats),
                ]
                print(name, session, mode, flush=True)
                subprocess.run(cmd, env=env, check=True)
                if mode == "fused" and not any(caches[mode].rglob("*.cubin")):
                    raise ValueError("No Triton artifacts in the run-specific cache")
        print(name, "done", flush=True)


# ---- Paired table comparisons for each startup condition
def _report(args: argparse.Namespace) -> None:
    src = RESULTS / args.name
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete run")
    meta = [json.loads(p.read_text()) for p in sorted(src.glob("grid_*.json"))]
    ref = meta[0]
    spec = ref["args"]
    if not (len(meta) == spec["shards"] and all(
        item == dict(ref, jobs=sorted(LONGDEV)[j::len(meta)], args=dict(spec, shard=j)) for j, item in enumerate(meta)
    )):
        raise ValueError("Mismatched workers")
    raw = pd.concat([pd.read_csv(p) for p in sorted(src.glob("process_*.csv"))], ignore_index=True)
    grid = pd.MultiIndex.from_product(
        [LONGDEV, GRID.keys(), ("fresh", "disk"), range(spec["repeats"] + 1)],
        names=["dataset", "mode", "session", "rep"],
    )
    if not grid.sort_values().equals(raw.set_index(grid.names).sort_index().index):
        raise ValueError("Incomplete process matrix")
    if (raw.groupby("dataset").row_key.nunique().max() > 1
            or not np.isfinite(raw[["auc", "logloss", "wall_ms"]]).all().all()):
        raise ValueError("Inconsistent split or values")
    reader = raw[raw["mode"].isin(["reader", "fused"])]
    parity = reader.groupby("dataset", as_index=False).prediction.nunique()
    raw["phase"] = np.where(raw.rep == 0, raw.session, "warm")
    med = raw.groupby(["dataset", "phase", "mode"], as_index=False).median(numeric_only=True)
    for comparison in ("full", "official", "reader"):
        base = med[med["mode"] == comparison].set_index(["dataset", "phase"]).wall_ms
        med = med.join(base.rename("base"), on=["dataset", "phase"])
        med["log_speed_" + comparison] = np.log(med.pop("base") / med.wall_ms)
    avg = med.groupby(["phase", "mode"], as_index=False).mean(numeric_only=True)
    for comparison in ("full", "official", "reader"):
        avg["speed_" + comparison] = np.exp(avg["log_speed_" + comparison])
    out = RESULTS / args.summary
    out.mkdir(exist_ok=False)
    for name, data in (("summary", avg), ("tables", med), ("pairs", raw), ("parity", parity)):
        data.to_csv(out / f"{name}.csv", index=False, mode="x")
    print("saved", len(raw), "uninitialized fraction", raw.process_uninitialized.mean(),
          "mismatch tables", int((parity.prediction != 1).sum()))


def main() -> None:
    """Run or summarize a new isolated cold-start grid."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--dataset", choices=LONGDEV)
    p.add_argument("--mode", choices=GRID)
    p.add_argument("--session", choices=("fresh", "disk"))
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if (not 0 <= args.shard < args.shards <= len(LONGDEV) or args.repeats < 1
            or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in (args.name, args.summary or args.name))
            or bool(args.dataset) != bool(args.mode) or bool(args.mode) != bool(args.session)):
        p.error("Invalid startup arguments")
    if args.summary:
        _report(args)
    elif args.dataset:
        _worker(args)
    else:
        _study(args)


if __name__ == "__main__":
    main()
