"""Time exact cached inference with and without a table-local query CUDA graph.

    RUNNER=study_selective_query_graph GPUS=3,4,5,6,7 bash scripts/study_selective.sh a152_cache
    python scripts/study_selective_query_graph.py --name a152_cache --summary st152_cache

Both reference and compressed KV caches use the same execution option.
Every timed repeat includes raw table transformation, static buffer transfer
when used, the entire GPU path and the final probability copy back to CPU.
Graph preparation and ordinary cache fit are separately reported. Input row
identities change on every call to check that captured values are not stale.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import random
import re

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import eval_clf as bench
from _selective_splits import LONGDEV, iter_tables
from benchmark_selective_scale import OFFICIAL, RESULTS, _new, _resolve
from profile_selective import LOGS, _clock
from tabicl.selective import AnchorClassifier


# ---- A shape-specific runner with explicit resource accounting
POINTS = ("t1_codeskv_first/1/0", "a1_guided_codesidx_4096_first/1/f25",
          "a1_guided_codesalignidx_4096_first/1/f25", "a1_guided_codesalignidx_4096_first/1/f50")


@dataclass
class QueryGraph:
    """One fitted estimator, fixed device, cache lifetime and input batch size."""

    estimator: AnchorClassifier
    inputs: Tensor
    outputs: Tensor
    graph: torch.cuda.CUDAGraph

    @classmethod
    @torch.no_grad()
    def capture(cls, clf: AnchorClassifier, raw) -> QueryGraph:
        """Warm up on a separate stream. Capture only the query's device computation."""
        if clf.kv_ is None or not isinstance(clf, AnchorClassifier):
            raise ValueError("Expected one fitted cached estimator")
        x = clf._query(raw).contiguous()
        device = x.device
        with torch.cuda.device(device):
            caller, stream = torch.cuda.current_stream(), torch.cuda.Stream()
            stream.wait_stream(caller)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                static = x.clone()

                def predict() -> Tensor:
                    return clf._correct(static, clf._deep(static)).softmax(1)

                for _ in range(2):
                    predict()
                graph.capture_begin()
                try:
                    output = predict()
                finally:
                    graph.capture_end()
            caller.wait_stream(stream)
        return cls(clf, static, output, graph)

    @torch.no_grad()
    def predict_proba(self, raw) -> np.ndarray:
        """Read a different batch of exactly the captured size, synchronously."""
        if len(raw) != len(self.inputs):
            raise ValueError("The graph expects one exact batch size")
        x = self.estimator._query(raw)
        self.inputs.copy_(x)
        self.graph.replay()
        order = next(iter(self.estimator.engine_.ensemble_generator_.class_shuffles_.values()))[0]
        return self.outputs.cpu().numpy()[:, order]


# ---- Paired, interleaved replay measurements
@torch.no_grad()
def _measure(cfg: argparse.Namespace, data: tuple, point: str) -> list[dict]:
    dataset, split, train, labels, query, _ = data
    method, args = _resolve(cfg, point, len(labels), "amp")
    seed = bench._seed(dataset, split, 17)
    rng = random.Random(seed)
    gc.collect()
    start = _clock()
    clf = _new(method, args, seed)
    clf.fit(train, labels)
    fit = 1000 * (_clock() - start)
    records = []
    for cap in cfg.caps:
        q = len(query) if not cap else cap
        if q > len(query):
            raise ValueError("Not enough rows")
        initial = query.iloc[:q]
        clf.predict_proba(initial)
        live = torch.cuda.memory_allocated()
        t0 = _clock()
        runner = QueryGraph.capture(clf, initial)
        setup = 1000 * (_clock() - t0)
        resident = (torch.cuda.memory_allocated() - live) / 2**20
        for rep in range(-1, cfg.reps):
            selected = np.random.default_rng(seed + rep + 7).permutation(len(query))[:q]
            raw = query.iloc[selected]
            methods = ["eager", "graph"]
            rng.shuffle(methods)
            times, pred = {}, {}
            for mode in methods:
                impl = clf if mode == "eager" else runner
                t0 = _clock()
                pred[mode] = impl.predict_proba(raw)
                times[mode] = 1000 * (_clock() - t0)
            diff = np.abs(pred["eager"] - pred["graph"])
            if not np.isfinite(diff).all() or diff.max() > 1e-5:
                raise RuntimeError(f"Graph prediction mismatch {dataset} {point} {cap} {diff.max()}")
            if rep >= 0:
                records.append(dict(
                    dataset=dataset, point=point, n=len(train), k=len(clf.ids_), cap=cap, q=q, rep=rep,
                    setup_ms=setup, cache_fit_ms=fit, graph_mib=resident, eager=times["eager"], graph=times["graph"],
                    max_diff=float(diff.max()), mean_diff=float(diff.mean()),
                ))
        print(dataset, point, q, times, flush=True)
        del runner
    return records


def _summary(args: argparse.Namespace) -> None:
    """Compute speed ratios from medians on paired query identities."""
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete execution")
    raw = pd.concat([pd.read_csv(path) for path in (RESULTS / args.name).glob("replay_*.csv")])
    keys = ["dataset", "point", "cap"]
    grid = pd.MultiIndex.from_product([LONGDEV, args.points, args.caps, range(args.reps)], names=[*keys, "rep"])
    if not grid.sort_values().equals(raw.set_index([*keys, "rep"]).index.sort_values()):
        raise ValueError("Invalid timing grid")
    med = raw.groupby(keys, as_index=False).median(numeric_only=True)
    dense = med[med.point == POINTS[0]].set_index(["dataset", "cap"])
    for key in ("eager", "graph"):
        med["speed_" + key] = dense[key].reindex(med.set_index(["dataset", "cap"]).index).to_numpy() / med[key]
    med["replay_speed"] = med.eager / med.graph
    groups = med.groupby(["point", "cap"])
    summary = groups.mean(numeric_only=True)
    for key in ("speed_eager", "speed_graph", "replay_speed"):
        summary[key] = groups[key].apply(lambda values: np.exp(np.log(values).mean()))
    dst = RESULTS / args.summary
    dst.mkdir(exist_ok=False)
    summary.reset_index().to_csv(dst / "summary.csv", index=False, mode="x")
    med.to_csv(dst / "tables.csv", index=False, mode="x")
    raw.to_csv(dst / "runs.csv", index=False, mode="x")
    print("Verified", len(raw), "paired batches. Maximum absolute error", raw.max_diff.max())


def main() -> None:
    """Fit and compare complete cached predictors on native long development tasks."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--points", nargs="+", default=POINTS)
    p.add_argument("--caps", nargs="+", type=int, default=[64, 2048, 0])
    p.add_argument("--reps", type=int, default=5)
    args = p.parse_args()
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in [args.name, args.summary or args.name])
            or not 0 <= args.shard < args.shards <= len(LONGDEV) or min(args.caps) < 0 or args.reps < 1):
        p.error("Invalid run name or shard")
    if args.summary:
        _summary(args)
        return
    args.target, args.ckpt = 8192, OFFICIAL
    args.suite, args.min_train, args.max_features, args.datasets = "longdev", 16384, 0, ""
    args.max_train = args.max_test = None
    root = RESULTS / args.name
    root.mkdir(exist_ok=True)
    records = []
    for data in iter_tables(args):
        for point in args.points:
            records.extend(_measure(args, data, point))
    pd.DataFrame(records).to_csv(root / f"replay_{args.shard:02d}.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
