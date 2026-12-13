"""Repeat full fresh model fits in a single A800 process, with no model caches.

    RUNNER=study_selective_serial_predictions GPUS=7 bash scripts/study_selective.sh a302_stream
    python scripts/study_selective_serial_predictions.py --name a302_stream --summary repeated_302

Read the development tables only. Record probability and tree hashes, not
the examples or the probabilities. A process-serial experiment with a
synchronization after every model is not a throughput benchmark.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import torch

import _selective_delivery as study
import _selective_interaction_reader as readers
import study_selective_serial_pool as memory
from study_selective_bound import _bounded


# ---- Retain one exact output fingerprint per dataset and per table construction
MODES = ("separate", "cycle", "pin_stream")
PASSES = 5
POINT = "barepairvariance25"


@torch.no_grad()
def _exercise(args: argparse.Namespace, name: str, batch: tuple) -> dict:
    split, x, y, q, _, _, _ = batch
    seed = study.bench._seed(name, split, 17)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = readers.InteractionReader(args.ckpt, (len(x) + 3) // 4, sample_seed=seed)
    model.fit(x, y)
    proba = model.predict_proba(q)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000
    if (not np.isfinite(proba).all() or (proba < 0).any() or not np.allclose(proba.sum(1), 1., atol=2.e-5)
            or len(model.probes_) or model.n_contexts_ != 1 or len(model.ids_) != (len(x) + 3) // 4):
        raise ValueError("Unexpected prediction")
    return dict(dataset=name, n=len(x), q=len(q), latency_ms=ms, peak=torch.cuda.max_memory_allocated() / 2**20,
                probability=hashlib.sha256(np.ascontiguousarray(proba).tobytes()).hexdigest(),
                tree=memory.baseline._digest(model.posterior_.tree.complete), selected=study._selection_sha(model))


def _run(args: argparse.Namespace) -> None:
    tables = study._tasks(args)
    batches = [(t["dataset"], next(iter(study._tables(args, t)))) for t in tables]
    if len(batches) != 8 or len(set(name for name, batch in batches)) != 8:
        raise ValueError("Development inventory changed")
    root = study.scale.RESULTS / args.name
    root.mkdir(exist_ok=False)
    meta = study.native._manifest(args, tables)
    for path in [__file__, readers.__file__, study.__file__, memory.__file__, memory.baseline.__file__,
                 readers.compact.__file__, study.extra.__file__]:
        meta["hashes"][str(path)] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    with (root / "config.json").open("x") as f:
        json.dump(dict(point=POINT, modes=MODES, passes=PASSES, **meta), f, default=str)
    for mode in MODES:
        gc.collect()
        torch.cuda.empty_cache()
        rows = []
        with memory._pool(mode):
            for rep in range(PASSES):
                for key, batch in batches:
                    record = _exercise(args, key, batch)
                    gc.collect()
                    before = memory.baseline._measure()
                    if before["free"] < 8192:
                        raise RuntimeError("Stopped before device exhaustion")
                    if mode == "cycle" and key == batches[-1][0]:
                        torch.cuda.empty_cache()
                    rows.append(dict(mode=mode, rep=rep, before=before["reserved"], **record,
                                     **memory.baseline._measure()))
                print(mode, rep, rows[-1]["private"], rows[-1]["reserved"], flush=True)
        pd.DataFrame(rows).to_csv(root / f"{mode}.csv", mode="x", index=False)


# ---- Compare after each complete sequence, including after release in cycle mode
def _verify(raw: pd.DataFrame) -> pd.DataFrame:
    expected = [(mode, i) for mode in MODES for i in range(PASSES)]
    frames = raw.groupby(["mode", "rep"], sort=False)
    metrics = ["latency_ms", "peak", "allocated", "reserved", "private", "active_private", "before"]
    if (list(frames.size().index) != expected
            or raw.dataset.nunique() != 8 or not frames.size().eq(8).all()
            or raw.duplicated(["mode", "rep", "dataset"]).any() or raw.isna().any().any()
            or not np.isfinite(raw[metrics]).all().all() or raw.latency_ms.le(0).any()):
        raise ValueError("Incomplete or invalid sequence")
    if (raw.groupby("dataset")[["n", "q", "probability", "tree", "selected"]].nunique().ne(1).any().any()
            or any(not raw[col].str.fullmatch("[a-f0-9]{64}").all() for col in ("probability", "tree"))):
        raise ValueError("Released memory changed a fitted model or its outputs")
    order = raw.dataset.iloc[:8].tolist()
    if any(g.dataset.tolist() != order for _, g in frames):
        raise ValueError("Table order changed")
    rows = []
    for mode, data in raw.groupby("mode", sort=False):
        warm, last = data.iloc[7], data.iloc[-1]
        row = dict(mode=mode, rows=len(data), post_warm=len(data) - 8, datasets=len(order),
                   median=data.latency_ms.iloc[8:].median(), peak=data.peak.max(),
                   pre_release=data.before.max(), min_free=data.free.min())
        for key in ("allocated", "reserved", "private", "active_private"):
            row[key] = last[key]
            row[key + "_growth"] = last[key] - warm[key]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """Measure or validate all ordered construction sequences."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.set_defaults(collection="development", seed=42, catalog="a53_catalog", ckpt=study.scale.OFFICIAL,
                   tabarena_repeats=1, train_cap=0, query_cap=0, target=8192, original_delta=False)
    args = p.parse_args()
    if (args.shard or args.shards != 1 or not all(re.fullmatch("[A-Za-z0-9_-]+", v)
                                                  for v in (args.name, args.summary or args.name))):
        p.error("One process, one device and plain study identifiers required")
    if not args.summary:
        with _bounded():
            _run(args)
        return
    if (study.native.LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete repetition study")
    root = study.scale.RESULTS / args.name
    raw = pd.concat([pd.read_csv(root / f"{mode}.csv") for mode in MODES], ignore_index=True)
    summary = _verify(raw)
    dest = study.scale.RESULTS / args.summary
    dest.mkdir(exist_ok=False)
    raw.to_csv(dest / "tables.csv", mode="x", index=False)
    summary.to_csv(dest / "summary.csv", mode="x", index=False)
    print("Verified", len(raw), "prediction, partition and tree fingerprints")


if __name__ == "__main__":
    main()
