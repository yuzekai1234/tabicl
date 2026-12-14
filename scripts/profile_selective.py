"""Attribute cold cost on native-length development tables (diagnostic only).

Example on A800:
    GPUS=0,1,2,3,4,5,6,7 bash scripts/profile_selective.sh a77_cost
    python scripts/profile_selective.py --name a77_cost --summary c77_cost

Add --train_caps 8192 16384 32768 0 to measure a fixed stratified support
subsample at each scale, preserving all production queries with --caps 0.
Time fixed-precision tiled paths with the same preprocessing. CUDA events
bracket calls on the current stream. They can include host launch gaps.
Instrumentation and the separate phase synchronization make these diagnostic
measurements unsuitable for reporting final end-to-end speedups.
For a cross-fitted profile add --points t1_codes_first/1/0
    a1_sample_codesfold_4096_first/1/f25 --caps 0
The three folded calibration fits share one dictionary. The geometry, bank,
masked terms and regression times are contained in posterior_fit.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
import gc
import hashlib
import json
from pathlib import Path
import random
import re
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import eval_clf as bench
from _selective_splits import LONGDEV, iter_tables
from benchmark_selective_scale import OFFICIAL, RESULTS, _new, _resolve
from study_selective_anchor import DeepLedger
from tabicl import TabICLClassifier
from tabicl._model import _anchor_calibration, _anchor_equality, _anchor_groups, _anchor_order
from tabicl._model import _anchor_distinct, _anchor_policy, _anchor_posterior, _anchor_selection
from tabicl._model import _anchor_exclusion, _anchor_fold, _anchor_ivf, _anchor_metric
from tabicl._model import _partition_plan, _support_value, _tiled_context
from tabicl._model.interaction import RowInteraction
from tabicl._sklearn import classifier
from tabicl.selective import AnchorClassifier, PartitionClassifier
from tabicl.selective import _device_table, _partition_classifier


# ---- Resource attribution
ROOT = Path(__file__).resolve().parents[1]
LOGS = Path("/data/yzk/tabicl/logs/selective")
POINTS = [
    "t1_dense_inherit/1/0", "t1_dense_first/1/0", "t1_sample_first/1/f75",
    "t2_gate_continuous_value_soft_first/1/f90", "t2_gate_continuous_value_mass90_first/1/f90",
    "t4_gate_continuous_value_top2_first/1/f90", "t4_gate_continuous_value_mass90_first/1/f75",
]


class _Timer:
    def __init__(self):
        self.calls = defaultdict(list)
        self.query_slots = 0
        self.real_queries = 0

    def _wrap(self, name: str, fn):
        def measured(*args, **kwargs):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            values = fn(*args, **kwargs)
            stop.record()
            self.calls[name].append((start, stop))
            if name == "packed":
                self.query_slots = values[2]
                self.real_queries = (values[1] > 0).sum()
            return values
        return measured

    def track(self, manager: ExitStack) -> None:
        """Observe stage boundaries without modifying weights or scores."""
        for name, obj, attribute in (
            ("load", TabICLClassifier, "_load_model"),
            ("preprocess", TabICLClassifier, "fit"),
            ("preprocess", _device_table, "fit_device"),
            ("codes", _device_table.ColumnCodes, "fit_transform"),
            ("scale", _device_table.DeviceScale, "fit"),
            ("plan", _partition_classifier, "build_partition"),
            ("gate", _partition_plan, "axis_evidence"),
            ("cut", _partition_plan, "neighborhood_partition"),
            ("order", _partition_plan, "ordered_partition"),
            ("thin", _partition_plan, "thin_partition"),
            ("influence", _support_value, "row_value"),
            ("influence", _anchor_selection, "row_value"),
            ("selection", _anchor_policy.AnchorPlan, "build"),
            ("input_fit", _anchor_groups.RankGroups, "fit"),
            ("repeat_fit", _anchor_equality.EqualRows, "build"),
            ("input_votes", AnchorClassifier, "_extra"),
            ("posterior_fit", _anchor_posterior.OmittedPrior, "fit"),
            ("posterior_read", _anchor_posterior.OmittedPrior, "read"),
            ("posterior_fit", _anchor_fold.FoldPrior, "fit"),
            ("posterior_read", _anchor_fold.FoldPrior, "read"),
            ("geometry", _anchor_fold.FoldGeometry, "fit"),
            ("bank", _anchor_fold.FoldBank, "build"),
            ("fold_terms", _anchor_fold.FoldBank, "training"),
            ("fold_readout", _anchor_fold.FoldReadout, "fit"),
            ("fold_near", _anchor_fold, "_neighbors"),
            ("primary", _anchor_fold, "column_scale_gain"),
            ("self_rank", _anchor_fold, "rank_without_self"),
            ("posterior_write", _anchor_posterior.RowMessage, "__call__"),
            ("projection_fit", _anchor_posterior.Pullback, "fit"),
            ("index", AnchorClassifier, "_build_index"),
            ("self_remove", _anchor_posterior, "exclude_labels"),
            ("self_search", _anchor_exclusion, "_neighbors"),
            ("self_rank", _anchor_exclusion, "rank_without_self"),
            ("fit_lists", _anchor_ivf.InvertedBank, "build"),
            ("search_lists", _anchor_ivf.InvertedBank, "search"),
            ("fit_scales", _anchor_metric.SupportMap, "fit"),
            ("tree_fit", _anchor_distinct.LeafMemory, "fit"),
            ("tree_query", _anchor_distinct.LeafMemory, "terms"),
            ("tie_index", _anchor_distinct.DistinctIndex, "build"),
            ("neighbors", _anchor_distinct.DistinctIndex, "neighbors"),
            ("metric", _anchor_calibration.MetricMemory, "fit"),
            ("primary", _anchor_calibration, "column_scale_gain"),
            ("primary", _anchor_policy, "column_scale_gain"),
            ("primary", _anchor_groups, "column_scale_gain"),
            ("secondary", _anchor_order.ConditionalOrder, "fit"),
            ("queries", AnchorClassifier, "_query"),
            ("correct", AnchorClassifier, "_correct"),
            ("terms", AnchorClassifier, "_evidence"),
            ("neighbors", _anchor_calibration, "nearest_keys"),
            ("rank", _anchor_order.ConditionalOrder, "terms"),
            ("readout", _anchor_calibration, "_solve"),
            ("queries", PartitionClassifier, "_queries"),
            ("packed", _partition_classifier, "packed_prediction"),
            ("rows", _tiled_context, "tiled_rows"),
            ("columns", _tiled_context, "_columns"),
            ("row_transformer", RowInteraction, "_aggregate_embeddings"),
            ("icl", _tiled_context, "read_context"),
        ):
            manager.enter_context(patch.object(obj, attribute, self._wrap(name, getattr(obj, attribute))))
            self.calls[name] = []

    def results(self) -> dict:
        """Summed time for named phases. Some include smaller nested phases."""
        torch.cuda.synchronize()
        data = {name: sum(a.elapsed_time(b) for a, b in pairs) for name, pairs in self.calls.items()}
        data["local_preprocess"] = data["preprocess"] - data["load"]
        data["other_encoder"] = data["rows"] - data["columns"] - data["row_transformer"]
        data["routing_dispatch"] = max(0., data["packed"] - data["rows"] - data["icl"])
        return data


def _clock() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def _measure(cfg: argparse.Namespace, data: tuple, name: str, count: int) -> dict:
    dataset, split, train, labels, query, _ = data
    q = count or len(query)
    if q > len(query):
        raise ValueError("Query cap too large for this task")
    query = query.iloc[:q]
    method, args = _resolve(cfg, name, len(labels), "amp")
    seed = bench._seed(dataset, split, cfg.sample_seed)
    gc.collect()
    profile = _Timer()
    with ExitStack() as stack:
        profile.track(stack)
        estimator = _new(method, args, seed)
        if isinstance(estimator, AnchorClassifier) and estimator.cache:
            raise ValueError("Stage attribution uses a joint support and query forward. Use scale for KV latency.")
        torch.cuda.reset_peak_memory_stats()
        start = _clock()
        estimator.fit(train, labels)
        mid = _clock()
        stats = None
        if isinstance(estimator, AnchorClassifier):
            ledger = DeepLedger(estimator.engine_.model_.icl_predictor)
            proba, stats = ledger.measure(lambda: estimator.predict_proba(query))
        else:
            proba = estimator.predict_proba(query)
        end = _clock()
        peak = torch.cuda.max_memory_allocated() / 2**20
    if not np.isfinite(proba).all() or not np.allclose(proba.sum(1), 1., atol=1e-5):
        raise ValueError("Invalid output probabilities")
    slots = profile.query_slots or q
    work = int(profile.real_queries) or q
    groups, k, n = estimator.n_contexts_, args.k or len(train), len(train)
    if slots < work or not q <= work <= q * groups:
        raise ValueError("Inconsistent query accounting")
    probes = len(getattr(estimator, "probes_", ()))
    slots += probes
    if stats is not None:
        depth = len(stats["calls"])
        for key, value in (("calls", 1), ("support", k), ("summary", 0), ("query", slots),
                           ("pairs", k * k), ("query_pairs", k * slots)):
            if stats[key] != [value] * depth:
                raise ValueError("Deep support or query budget mismatch")
    return dict(
        dataset=dataset, n=n, d=train.shape[1], q=q, cap=count, point=name, k=k, groups=groups,
        probes=probes, visits=work / q, padded_visits=(slots - probes) / q, row_ratio=(groups * k + slots) / (n + q),
        support_ratio=groups * k / n, pairs=(groups * k + slots) * k / ((n + q) * n),
        fit=(mid - start) * 1000, predict=(end - mid) * 1000, cold=(end - start) * 1000, peak_mib=peak,
        **profile.results(),
    )


def _summarize(args: argparse.Namespace) -> None:
    root = RESULTS / args.name
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Missing worker completion")
    files = sorted(root.glob("timing_*.csv"))
    meta = [json.loads(p.with_suffix(".json").read_text()) for p in files]
    spec = meta[0]
    if len(meta) != spec["args"]["shards"] or any(m != dict(spec, args=dict(spec["args"], shard=i))
                                                for i, m in enumerate(meta)):
        raise ValueError("Inconsistent worker metadata")
    data = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    keys = ["dataset", "point", "cap"]
    grid = [LONGDEV, spec["args"]["points"], spec["args"]["caps"]]
    if "train_caps" in spec["args"]:
        keys.append("train_cap")
        grid.append(spec["args"]["train_caps"])
    expected = pd.MultiIndex.from_product(
        [*grid, range(spec["args"]["reps"])],
        names=[*keys, "rep"],
    )
    if (not expected.sort_values().equals(data.set_index([*keys, "rep"]).sort_index().index)
            or not np.isfinite(data.select_dtypes("number")).all().all()):
        raise ValueError("Invalid timing grid")
    med = data.groupby(keys, as_index=False).median(numeric_only=True)
    for part in ("preprocess", "plan", "rows", "columns", "row_transformer", "icl", "routing_dispatch",
                 "selection", "index", "correct", "neighbors", "rank", "readout",
                 "posterior_fit", "posterior_read", "posterior_write", "projection_fit",
                 "geometry", "bank", "fold_terms", "fold_readout"):
        if part in med:
            med[part + "_ratio"] = med[part] / med.cold
    summary = med.groupby(keys[1:], as_index=False).mean(numeric_only=True)
    dst = RESULTS / args.summary
    dst.mkdir(exist_ok=False)
    for tag, frame in (("tables", med), ("summary", summary), ("pairs", data)):
        frame.to_csv(dst / f"{tag}.csv", index=False, mode="x")
    print("Saved", len(data), "diagnostic observations to", dst)


# ---- Command line
def main() -> None:
    """Profile independent tasks, or reduce a complete run."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample_seed", type=int, default=17)
    p.add_argument("--points", nargs="+", default=POINTS)
    p.add_argument("--caps", nargs="+", type=int, default=[2048, 0])
    p.add_argument("--train_caps", nargs="+", type=int, default=[0])
    p.add_argument("--reps", type=int, default=2)
    args = p.parse_args()
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in [args.name, args.summary or args.name])
            or not 0 <= args.shard < args.shards <= len(LONGDEV) or min(args.caps) < 0 or args.reps < 1
            or any(len(set(v)) != len(v) for v in (args.points, args.caps, args.train_caps))
            or any(t != 0 and t < 1024 for t in args.train_caps)):
        p.error("Invalid names or timing grid")
    if args.summary:
        _summarize(args)
        return
    args.target, args.ckpt = 8192, OFFICIAL
    args.suite, args.min_train, args.max_features, args.datasets = "longdev", 16384, 0, ""
    args.max_train = args.max_test = None
    root = RESULTS / args.name
    root.mkdir(exist_ok=True)
    dst = root / f"timing_{args.shard:02d}.csv"
    files = [Path(__file__), Path(bench.__file__), OFFICIAL, Path(classifier.__file__)]
    files += [ROOT / f"scripts/{name}.py" for name in ("benchmark_selective_scale", "benchmark_selective_real",
                                                       "study_selective_anchor")]
    for folder in ("_model", "selective"):
        files += sorted((ROOT / "src/tabicl" / folder).glob("*.py"))
    hashes = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    with dst.with_suffix(".json").open("x") as fp:
        json.dump(dict(hashes=hashes, args=vars(args)), fp, default=str)
    results = []
    for data in iter_tables(args):
        rng = random.Random(bench._seed(data[0], 0, "profile"))
        tables = {}
        name, split, x, y, query, truth = data
        for upper in args.train_caps:
            selected = bench._subsample(np.arange(len(y)), y, upper or None, bench._seed(name, split))
            tables[upper] = (name, split, x.iloc[selected], y[selected], query, truth)
        grid = [(point, cap, upper) for point in args.points for cap in args.caps for upper in args.train_caps]
        for rep in range(-1, args.reps):
            rng.shuffle(grid)
            for point, cap, upper in grid:
                record = _measure(args, tables[upper], point, cap)
                if rep >= 0:
                    results.append(dict(**record, rep=rep, train_cap=upper))
            print(data[0], rep, flush=True)
    pd.DataFrame(results).to_csv(dst, mode="x", index=False)
    print("DONE", len(results), flush=True)


if __name__ == "__main__":
    main()
