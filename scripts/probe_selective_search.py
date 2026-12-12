"""Measure full-memory lookup by score tile size without changing the deployed path.

    GPUS=0,1,2,3,4,5,6,7 bash scripts/probe_selective_search.sh a80_search
    python scripts/probe_selective_search.py --name a80_search --summary s80_search

All support keys are eligible for each prediction. Every branch uses the same
FP32 input. Different GEMM sizes and ties in top-k may alter neighbor IDs.
Record this explicitly together with any change in the final routing weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import pandas as pd
import torch

import eval_clf as bench
from _selective_splits import LONGDEV, iter_tables
from benchmark_selective_scale import OFFICIAL, RESULTS
from tabicl._model._neighborhood_cut import _neighbors
from tabicl._model._routed_search import nearest_keys, region_votes
from tabicl.selective import PartitionClassifier


# ---- Fixed bank and probes
ROOT = Path(__file__).resolve().parents[1]
LOGS = Path("/data/yzk/tabicl/logs/selective")
CASES = ("probes", "queries", "small")


def _run(clf: PartitionClassifier, x: torch.Tensor, rows: torch.Tensor, case: str, bits: int) -> torch.Tensor:
    layout = clf.partition_.layout
    if case == "probes":
        bank = layout.index.bank
        if not bits:
            return _neighbors(bank, rows)
        return nearest_keys(bank, bank[rows], 32, 1 << bits, rows)
    queries = x if case == "queries" else x[:2048]
    if not bits:
        return layout.weights(queries)
    return region_votes(layout.index, layout.owner, queries, 2, 2, 32, .125, 1 << bits)


def _now() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def _test(data: tuple, args: argparse.Namespace) -> list[dict]:
    name, split, train, labels, query, _ = data
    seed = bench._seed(name, split, args.sample_seed)
    estimator = PartitionClassifier(
        model_path=OFFICIAL, device="cuda:0", n_regions=2, active_rows=len(labels) // 2,
        use_amp=True, encoder="first", geometry="retain", sample_seed=seed,
    ).fit(train, labels)
    x = estimator._queries(query)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    rows = torch.randperm(len(train), device=x.device, generator=gen)[:8192]
    rng = random.Random(seed)
    observations = []
    for case in CASES:
        base = _run(estimator, x, rows, case, 0)
        methods = [0, *args.bits]
        for rep in range(-1, args.reps):
            rng.shuffle(methods)
            for bits in methods:
                torch.cuda.reset_peak_memory_stats()
                live = torch.cuda.memory_allocated()
                start = _now()
                result = _run(estimator, x, rows, case, bits)
                ms = (_now() - start) * 1000
                peak = (torch.cuda.max_memory_allocated() - live) / (1 << 20)
                if case == "probes":
                    delta = (base != result).float().mean(1)
                else:
                    delta = (base - result).abs().sum(1) / 2
                if rep >= 0:
                    observations.append(dict(
                        dataset=name, case=case, bits=bits, rep=rep, n=len(train), q=len(base), d=x.size(1),
                        ms=ms, peak=peak, delta=float(delta.mean()), worst=float(delta.max()),
                        affected=int((delta > 1e-6).sum()),
                    ))
                del result
        print(name, case, len(base), flush=True)
    return observations


# ---- Reduce the grid
def _summary(args: argparse.Namespace) -> None:
    root = RESULTS / args.name
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Cannot reduce failed or missing shards")
    files = sorted(root.glob("lookup_*.csv"))
    specs = [json.loads(p.with_suffix(".json").read_text()) for p in files]
    first = specs[0]
    cfg = first["args"]
    if len(files) != cfg["shards"] or any(item != dict(first, args=dict(cfg, shard=i))
                                         for i, item in enumerate(specs)):
        raise ValueError("Mixed environments, flags or code versions")
    observations = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    keys = ["dataset", "case", "bits"]
    grid = pd.MultiIndex.from_product(
        [LONGDEV, CASES, [0, *cfg["bits"]], range(cfg["reps"])], names=[*keys, "rep"]
    )
    if (not grid.sort_values().equals(observations.set_index([*keys, "rep"]).sort_index().index)
            or not np.isfinite(observations.select_dtypes("number")).all().all()):
        raise ValueError("Incomplete or invalid observations")
    med = observations.groupby(keys, as_index=False).median(numeric_only=True)
    ctrl = med[med.bits == 0].set_index(keys[:2]).ms.rename("baseline")
    med = med.join(ctrl, on=keys[:2])
    med["speed"] = med.baseline / med.ms
    summary = med.groupby(["case", "bits"], as_index=False).agg(
        mean_ms=("ms", "mean"), mean_baseline=("baseline", "mean"), peak=("peak", "max"),
        speed=("speed", lambda a: np.exp(np.mean(np.log(a)))), max_delta=("delta", "max"),
        worst=("worst", "max"), affected=("affected", "sum"),
    )
    dst = RESULTS / args.summary
    dst.mkdir(exist_ok=False)
    for name, frame in (("pairs", observations), ("tables", med), ("summary", summary)):
        frame.to_csv(dst / (name + ".csv"), mode="x", index=False)
    print("DONE", len(observations), flush=True)


def main() -> None:
    """Time lookup only, with one warmup."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--sample_seed", type=int, default=17)
    p.add_argument("--bits", type=int, nargs="+", default=[22, 23, 24, 25, 26, 27])
    p.add_argument("--reps", type=int, default=5)
    args = p.parse_args()
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in [args.name, args.summary or args.name])
            or not 0 <= args.shard < args.shards <= len(LONGDEV) or args.reps < 1
            or len(set(args.bits)) != len(args.bits) or not all(12 <= b <= 28 for b in args.bits)):
        p.error("Invalid name, shard or score tile size")
    if args.summary:
        _summary(args)
        return
    args.suite, args.min_train, args.max_features, args.datasets = "longdev", 16384, 0, ""
    args.max_train = args.max_test = None
    dst = RESULTS / args.name
    dst.mkdir(exist_ok=True)
    path = dst / f"lookup_{args.shard:02d}.csv"
    files = [Path(__file__), OFFICIAL, Path(bench.__file__), ROOT / "scripts/_selective_splits.py"]
    for folder in ("_model", "selective"):
        files += sorted((ROOT / "src/tabicl" / folder).glob("*.py"))
    hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    with path.with_suffix(".json").open("x") as fp:
        json.dump(dict(hashes=hashes, args=vars(args)), fp)
    out = [row for data in iter_tables(args) for row in _test(data, args)]
    pd.DataFrame(out).to_csv(path, mode="x", index=False)
    print("DONE", len(out), flush=True)


if __name__ == "__main__":
    main()
