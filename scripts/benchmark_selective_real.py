"""Time fit plus predict_proba on real tables, using the same sklearn views.

Run from the A800 deployment using benchmark_selective.sh with REAL=1:
    REAL=1 GPUS=0,1,2,3,4,5,6,7 bash scripts/benchmark_selective.sh real01 /path/to/reader.ckpt \
        --suite longdev --k 4096 --sampling conflict --repeats 3 --max_test 512

The timer includes loading weights from the filesystem, fitting preprocessing,
host-device copies, cache construction and ensemble prediction. It excludes
reading the data and metric calculation. Each repetition starts with a new
estimator. Timing is synchronized. Checkpoints and datasets are read-only.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
from pathlib import Path
import random
import time
import traceback
import warnings

import numpy as np
import torch

import eval_clf as bench
from _selective_splits import SUITES, iter_tables
from eval_selective import OFFICIAL, RESULTS
from tabicl import TabICLClassifier
from tabicl._model._active import cyclic_indices
from tabicl._model._anchor_policy import RULES
from tabicl._model._metric import MetricMemory
from tabicl._model._support_value import _contest, row_value
from tabicl._model._selective_cache import storage_bytes
from tabicl._model._tiled_context import PRECISIONS, tiled_logits
from tabicl._model._partition_plan import GEOMETRIES, SELECTIONS
from tabicl.selective import AnchorClassifier, AnchorEnsembleClassifier, PartitionClassifier, SelectiveClassifier
from tabicl.selective._anchor_classifier import READOUTS


# ---- Estimators
METHODS = ("dense", "reader", "compact", "kv", "repr", "reader_cache", "compact_cache")
TILED = {
    f"t{g}_{scheme}{suffix}_{policy}_{encoder}": (g, policy, encoder, geometry, thinning)
    for g in (2, 4, 8, 16, 32, 64, 128) for policy in ("soft", "hard", "top2", "mass90")
    for encoder in PRECISIONS
    for geometry in GEOMETRIES for scheme in ("cover" if geometry == "pca" else geometry,)
    for thinning in SELECTIONS for suffix in ("" if thinning == "random" else f"_{thinning}",)
}
TILED.update({f"t1_dense_{encoder}": (1, "soft", encoder, "pca", "random") for encoder in PRECISIONS})
TILED.update({f"t1_kv_{encoder}": (1, "soft", encoder, "pca", "random") for encoder in PRECISIONS})
DEVICE_FULL = {
    f"t1_{mode}{suffix}_{encoder}": (mode, suffix == "kv")
    for mode in ("codes", "device") for suffix in ("", "kv") for encoder in PRECISIONS
}
TILED.update({key: (1, "soft", key.rsplit("_", 1)[1], "pca", "random") for key in DEVICE_FULL})
# N neural supports, plus the same posterior as a one-quarter active run.
FULL_READOUT = {
    f"t1_codes{reader}{suffix}_{encoder}": bool(suffix)
    for reader in ("both", "fold") for suffix in ("", "fused") for encoder in PRECISIONS
}
TILED.update({key: (1, "soft", key.rsplit("_", 1)[1], "pca", "random") for key in FULL_READOUT})
SUBSETS = {
    f"t1_{kind}_{encoder}": (1, "soft", encoder, "pca", thinning)
    for kind, thinning in (("sample", "random"), ("impact", "value")) for encoder in PRECISIONS
}
DEVICE_SUBSETS = {
    f"t1_{mode}{kind}_{encoder}": (mode, thinning)
    for mode in ("codes", "device") for kind, thinning in (("sample", "random"), ("impact", "value"))
    for encoder in PRECISIONS
}
SUBSETS.update({key: (1, "soft", key.rsplit("_", 1)[1], "pca", v[1]) for key, v in DEVICE_SUBSETS.items()})
TILED.update(SUBSETS)
ANCHOR_GROUPS = {
    "input": "axis", "inputkv": "axis", "inputraw": "axis", "joint": "joint", "jointkv": "joint",
    "inputidx": "axis", "jointidx": "joint",
    "repeats": "repeats", "repeatsidx": "repeats", "repeatsraw": "repeats",
}
# Same ID controls with per-class minimum, one filtered bank and one distance search.
ANCHOR_FLOOR = {
    "floor": ("linear", "repeats", "conditional"),
    "hybrid": ("hybrid", "repeats", "conditional"),
    "normal": ("normal", "repeats", "conditional"),
    "hybridbase": ("hybrid", "none", "conditional"),
    "floorbase": ("linear", "none", "conditional"),
    "floorraw": ("linear", "repeats", "hold"),
    "subsetraw": ("linear", "none", "hold"),
    "codes": ("hybrid", "repeats", "conditional"),
    "device": ("hybrid", "repeats", "conditional"),
    "codesbase": ("hybrid", "none", "conditional"),
    "codesraw": ("linear", "repeats", "hold"),
    "codessubsetraw": ("linear", "none", "hold"),
}
# Matched order, class minimum and distances throughout. Aligned modes add
# a K-only trajectory through the same partitions as the visible bank.
LEAF_MODES = {
    "distinct": ("unique", "none", False, False),
    "mass": ("expand", "none", False, False),
    "low": ("unique", "low", True, True),
    "tree": ("unique", "deep", False, True),
    "align": ("unique", "deep", True, True),
    "search": ("unique", "deep", True, True),
    "fast": ("unique", "wide", True, True),
    "scan": ("unique", "none", False, False),
    "wide": ("unique", "wide", True, True),
    "long": ("unique", "long", True, True),
    "eager": ("unique", "deep", True, False),
}
LEAF_MODES.update({"codes" + name: spec for name, spec in LEAF_MODES.items()})
ANCHOR_FLOOR.update({name: ("hybrid", "repeats", spec[0]) for name, spec in LEAF_MODES.items()})
# Single bank consumed by K-row posterior projection. Direct variants
# spend no neural probe budget. The "prior" variant disables the write
# and retains exactly the same two-parameter output calibration.
ROW_MODES = {
    # memory, gain, readout, minimum class quota, omitted axis group
    "codesloo": ("wide", .5, "direct", 2048, "repeats"),
    "codeslooshift": ("wide", .5, "direct", 2048, "repeats"),
    "codeslooblend": ("wide", .5, "direct", 2048, "repeats"),
    "codeslooboth": ("wide", .5, "direct", 2048, "repeats"),
    "codesloobase": ("wide", 0., "direct", 2048, "repeats"),
    "codesloolocal": ("local", .5, "direct", 2048, "repeats"),
    "codesloolow": ("low", .5, "direct", 2048, "repeats"),
    "codescrossboth": ("wide", .5, "direct", 2048, "repeats"),
    "codescross": ("wide", .5, "direct", 2048, "repeats"),
    "codescrossshift": ("wide", .5, "direct", 2048, "repeats"),
    "codescrossblend": ("wide", .5, "direct", 2048, "repeats"),
    "codescrossbase": ("wide", 0., "direct", 2048, "repeats"),
    "codescrossfree": ("wide", .5, "direct", 0, "repeats"),
    "codescrossmix": ("wide", .5, "direct", 0, "repeats"),
    "codesmix": ("wide", .5, "direct", 2048, "repeats"),
    "codescrosslocal": ("local", .5, "direct", 2048, "repeats"),
    "codescrossbare": ("wide", .5, "direct", 2048, "none"),
    "codesproject": ("wide", .5, "direct", 0, "repeats"),
    "codesprojectfloor": ("wide", .5, "direct", 2048, "repeats"),
    "codesprojectlocal": ("local", .5, "direct", 0, "repeats"),
    "codesprojectonly": ("wide", .5, "direct", 0, "none"),
    "codesprojectbase": ("none", .5, "direct", 0, "repeats"),
    "codesprior": ("wide", 0., "posterior", 0, "repeats"),
    "codesposterior": ("wide", .5, "posterior", 0, "repeats"),
    "codesposteriorfloor": ("wide", .5, "posterior", 2048, "repeats"),
    "codesdualmemory": ("wide", .5, "unique", 2048, "repeats"),
}
ROW_MODES.update({"codesloofused" + suffix: ROW_MODES["codesloo" + (suffix or "both")]
                  for suffix in ("", "base", "shift")})
ROW_MODES.update({
    prefix + reader + suffix: ("wide", 0. if suffix == "base" else .5, "direct", 2048, "repeats")
    for prefix in ("codes", "") for reader in ("fold", "paired") for suffix in ("", "base", "shift", "plain", "fused")
})
# Official-view aliases allow the same algorithm in each ensemble member.
# "cut" and "count" reuse the same K IDs and labels without any learned lookup.
ROW_MODES.update({mode: ROW_MODES["codes" + mode] for mode in ("looboth", "looshift", "loobase", "loofused")})
ROW_MODES.update({mode: ("none", 0., "direct", 2048, "none") for mode in ("codescut", "codescount", "cut", "count")})
BOTH_PRIORS = {
    "looboth", "loobase", "loofused",
    "codesloofused", "codesloofusedbase", "codeslooboth", "codesloobase", "codesloolocal", "codesloolow", "codescrossboth",
}
BLENDED = BOTH_PRIORS | {
    "codespaired", "codespairedbase", "codespairedfused", "paired", "pairedbase", "pairedfused",
    "codesfold", "codesfoldbase", "codesfoldfused", "fold", "foldbase", "foldfused",
    "codeslooblend",
    "codescrossblend", "codescrossbase", "codescrossmix", "codesmix",
    "codescrosslocal", "codescrossbare",
}
ADJUSTED = BLENDED | {"codescount", "count", "looshift", "codesloofusedshift", "codescrossshift", "codeslooshift"}
ADJUSTED.update({"codesfoldshift", "foldshift", "codespairedshift", "pairedshift"})
ANCHOR_FLOOR.update({name: ("hybrid", spec[4], spec[2]) for name, spec in ROW_MODES.items()})
ANCHOR_FLOOR.update({m + "idx": v for m, v in ANCHOR_FLOOR.items() if not m.endswith("raw")})
ANCHORS = {
    f"a1_{rule}_{mode}_{limit}_{encoder}": (rule, mode, limit, encoder)
    for rule in RULES for mode in (*READOUTS, "condkv", "condidx", *ANCHOR_GROUPS, *ANCHOR_FLOOR)
    if mode != "posterior"
    for limit in (256, 512, 1024, 1536, 2048, 4096, 8192) for encoder in PRECISIONS
}
ENSEMBLES = {"am": "independent", "ash": "shared", "acy": "cycle"}
MULTI = {
    f"{prefix}_{rule}_{mode}_{limit}_{encoder}": (rule, mode, limit, encoder)
    for prefix in ENSEMBLES for rule in ("sample", "guided", "impact")
    for mode in ("input", "conditional", "hold", "repeats", "repeatsidx", "repeatsraw", *ANCHOR_FLOOR)
    if not mode.startswith(("codes", "device"))
    if prefix != "acy" or mode not in ANCHOR_FLOOR
    for limit in (1024, 4096) for encoder in PRECISIONS if prefix != "acy" or rule == "sample"
}
MULTI_FULL = {f"av_{encoder}": encoder for encoder in PRECISIONS}
ANCHORS.update(MULTI)
REGIONS = ("regions", "regions_cache")
SINGLE = {
    f"p{g}_{rule}_{policy}{cache}": (g, rule, policy)
    for g in (2, 4, 8, 16, 32, 64, 128) for rule in ("plain", "cover", "exchange")
    for policy in ("soft", "hard", "top2", "mass90") for cache in ("", "_cache", "_pack")
}


class _SampledControl(PartitionClassifier):
    """Single contiguous deep context, with the same full-table preprocessing.

    This speed control performs no routing. It keeps only K normalized rows
    for the neural network and never computes a useless neighborhood index
    for the stratified sample. It uses the unpartitioned tiled implementation.
    """

    @torch.no_grad()
    def fit(self, X, y):
        if self.active_rows < len(y) or self.cache or self.encoder == "standard":
            raise ValueError("The sampled baseline needs the cold, unpartitioned tiled path")
        super().fit(X, y)
        ids = _select_subset(self, self.thinning)
        self.support_ = self.support_[ids]
        self.labels_ = self.labels_[ids]
        self.support_slots_ = self.unique_support_ = len(ids)
        return self


def _select_subset(model: PartitionClassifier | AnchorClassifier, thinning: str) -> torch.Tensor:
    """Use identical sampling or deletion-effect scoring under both preprocessing paths."""
    labels = model.labels_.long()
    ids = cyclic_indices(labels, model.sample_rows, model.sample_seed, 0)
    if thinning == "value":
        classes = model.engine_.n_classes_
        bank = MetricMemory.fit(model.support_, labels, classes, model.sample_seed, steps=0)
        values = row_value(bank.bank, labels, classes, "value", model.sample_seed)
        ids = _contest(labels, ids, values, model.sample_seed + 17)
    return ids


class _DeviceSampledControl(AnchorClassifier):
    """No probe or index, same GPU transform and tiled encoder as the accelerated model."""

    @torch.no_grad()
    def fit(self, X, y):
        if self.active_rows < len(y) or self.cache:
            raise ValueError("Use the uncached full view before selecting rows")
        super().fit(X, y)
        self.ids_ = _select_subset(self, self.thinning)
        self.support_slots_ = self.unique_support_ = len(self.ids_)
        return self


class _FullBlendControl(AnchorClassifier):
    """Fit the K=N/4 reader, then give *all* N real rows to the native encoder.

    Nothing is written to hidden states or additional columns. Only the
    output ensemble uses the all-support posterior. No support reservation
    or class-prior shift is applied to the full deep predictor.
    """

    @torch.no_grad()
    def fit(self, X, y):
        if (self.cache or self.feature_groups != "none" or self.row_gain or self.readout != "direct"
                or (self.cross_read, self.prior_shift) not in (("loo", "both"), ("fold", True))
                or self.blend != .25):
            raise ValueError("Use the uncached full predictor with a matched shallow output only")
        n, requested = len(y), self.active_rows
        try:
            self.active_rows = (n + 3) // 4
            super().fit(X, y)
        finally:
            self.active_rows = requested
        self.partition_ = self.ids_
        self.ids_ = torch.arange(n, device=self.labels_.device)
        self.support_slots_ = self.unique_support_ = n
        self.shift_ = None
        return self

    @property
    def cache_bytes_(self) -> int:
        return super().cache_bytes_ + self.partition_.untyped_storage().nbytes()

    def _forward(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        engine = self.engine_
        raw = tiled_logits(
            engine.model_, torch.cat((self.support_, query))[None], self.labels_[None],
            engine.inference_config_, engine.n_classes_, self.precision_,
        )[0].float()
        return raw / engine.softmax_temperature, self.posterior_.read(query)


def _points(args: argparse.Namespace) -> dict[str, tuple[str, argparse.Namespace]]:
    """Resolve an optional list of method/view-count/K operating points."""
    if not args.points:
        return {method: (method, args) for method in args.methods}
    grid = {}
    for spec in args.points:
        method, v, k = spec.split("/")
        selective = method.startswith(("compact", "reader")) or method in REGIONS or method in SINGLE or method in ANCHORS
        if method in TILED:
            selective = TILED[method][0] != 1 or method in SUBSETS
        config = copy.copy(args)
        config.n_estimators, config.k = int(v), int(k)
        if method in REGIONS:
            if config.n_estimators % 4:
                raise ValueError("A four-region point requires a multiple of four views")
            # The A48 plain router reads features only, with no local label pool.
            config.sampling, config.pool, config.pool_metric = "regions", False, "angular"
        if method in SINGLE or method in TILED or (method in ANCHORS and method not in MULTI):
            if config.n_estimators != 1:
                raise ValueError("This model consumes exactly one preprocessing view")
            config.sampling, config.pool, config.pool_metric = method.removesuffix("_cache"), False, "angular"
        known = method in METHODS + REGIONS or method in SINGLE or method in TILED or method in ANCHORS or method in MULTI_FULL
        if (not known or config.n_estimators <= 0 or config.k < 0
                or selective != bool(config.k) or spec in grid or spec != f"{method}/{int(v)}/{int(k)}"):
            raise ValueError("Expected unique method/views/K, K=0 only for full models")
        grid[spec] = method, config
    return grid


def _new(method: str, args: argparse.Namespace, seed: int):
    common = dict(
        n_estimators=args.n_estimators, random_state=args.seed, device="cuda:0", use_amp=args.amp
    )
    if method in MULTI_FULL:
        count = common.pop("n_estimators")
        template = AnchorClassifier(
            model_path=OFFICIAL, active_rows=2**62, encoder=MULTI_FULL[method], sample_seed=seed, **common,
        )
        return AnchorEnsembleClassifier(template, count)
    if method in ANCHORS:
        selection, mode, limit, encoder = ANCHORS[method]
        count = common.pop("n_estimators")
        readout = mode if mode in READOUTS else ("hold" if mode.endswith("raw") else "conditional")
        representation, groups, readout = ANCHOR_FLOOR.get(
            mode, ("linear", ANCHOR_GROUPS.get(mode, "none"), readout),
        )
        spec = mode.removesuffix("idx")
        _, budget, replay, graph = LEAF_MODES.get(spec, (None, "none", False, False))
        floor = 2048 if mode in ANCHOR_FLOOR else 0
        row_memory, gain, _, floor, _ = ROW_MODES.get(spec, ("none", .5, readout, floor, groups))
        if spec == "codesdualmemory":
            budget, replay, graph = "wide", True, True
        reader = spec.removeprefix("codes")
        cross_read = next((key for key in ("fold", "paired", "loo") if reader.startswith(key)), None)
        template = AnchorClassifier(
            model_path=OFFICIAL, active_rows=args.k, selection=selection, probe_rows=limit,
            readout=readout, cache="index" if mode.endswith("idx") else mode.endswith("kv"),
            feature_groups=groups, min_class_rows=floor, representation=representation,
            row_memory=row_memory, row_gain=gain,
            fused_histogram=reader.startswith(("loofused", "foldfused", "pairedfused")),
            cross_read=cross_read or spec.startswith("codescross"),
            prior_shift="both" if spec in BOTH_PRIORS else spec in ADJUSTED, blend=.25 if spec in BLENDED else 0.,
            preprocessing=next((m for m in ("codes", "device") if mode.startswith(m)), "official"),
            leaf_memory=budget, leaf_replay=replay, leaf_graph=graph,
            inverted_min_keys=65536 if spec.endswith(("search", "fast", "scan", "dualmemory")) else 0,
            encoder=encoder, sample_seed=seed, **common,
        )
        if method in MULTI:
            return AnchorEnsembleClassifier(template, count, ENSEMBLES[method.split("_", 1)[0]])
        return template
    if method in TILED:
        groups, policy, encoder, geometry, thinning = TILED[method]
        common.pop("n_estimators")
        if method in FULL_READOUT:
            folded = method.startswith("t1_codesfold")
            return _FullBlendControl(
                model_path=OFFICIAL, active_rows=2**62, selection="sample", probe_rows=4096,
                readout="direct", min_class_rows=2048, preprocessing="codes", encoder=encoder,
                sample_seed=seed, row_memory="wide", row_gain=0.,
                cross_read="fold" if folded else "loo", prior_shift=True if folded else "both",
                blend=.25, fused_histogram=FULL_READOUT[method], **common,
            )
        if method in DEVICE_FULL or method in DEVICE_SUBSETS:
            mode, cache = DEVICE_FULL.get(method, (method.split("_")[1], False))
            cls = _DeviceSampledControl if method in DEVICE_SUBSETS else AnchorClassifier
            if method in DEVICE_SUBSETS:
                mode, thinning = DEVICE_SUBSETS[method]
            estimator = cls(
                model_path=OFFICIAL, active_rows=2**62, cache=cache, encoder=encoder,
                preprocessing=mode, sample_seed=seed, **common,
            )
            if method in DEVICE_SUBSETS:
                estimator.sample_rows, estimator.thinning = args.k, thinning
            return estimator
        if method.startswith("t1_kv_"):
            return AnchorClassifier(
                model_path=OFFICIAL, active_rows=2**62, cache=True, encoder=encoder, sample_seed=seed, **common,
            )
        cls = _SampledControl if method in SUBSETS else PartitionClassifier
        result = cls(
            model_path=OFFICIAL, active_rows=args.k if groups > 1 else 2**62, n_regions=max(2, groups),
            allocation="cover", routing=policy, encoder=encoder, sample_seed=seed, context_batch_size=groups,
            geometry=geometry, thinning=thinning,
            fp32_columns=args.fp32_columns if groups > 1 or method in SUBSETS else args.dense_fp32_columns, **common,
        )
        if method in SUBSETS:
            result.sample_rows = args.k
        return result
    if method in SINGLE:
        groups, allocation, routing = SINGLE[method]
        common.pop("n_estimators")
        return PartitionClassifier(
            model_path=OFFICIAL, active_rows=args.k, n_regions=groups, allocation=allocation, routing=routing,
            sample_seed=seed, cache=method.endswith("_cache"), fp32_columns=args.fp32_columns, **common,
            context_batch_size=groups if method.endswith("_pack") else 1,
        )
    if method in ("reader", "reader_cache", "compact", "compact_cache") + REGIONS:
        compact = method.startswith("compact") or method in REGIONS
        return SelectiveClassifier(
            model_path=OFFICIAL if compact else args.ckpt, active_rows=args.k, sampling=args.sampling, sample_seed=seed,
            cache=method.endswith("_cache"), pool=args.pool, memory="features" if compact else "rows", **common,
            fp32_columns=args.fp32_columns, pool_metric=args.pool_metric,
        )
    return TabICLClassifier(
        model_path=OFFICIAL, allow_auto_download=False, kv_cache=False if method == "dense" else method,
        use_fa3=False, **common,
        inference_config={"COL_CONFIG": {"use_amp": False}} if args.dense_fp32_columns else None,
    )


def _storage(clf) -> int:
    if isinstance(clf, (AnchorClassifier, AnchorEnsembleClassifier, SelectiveClassifier, PartitionClassifier)):
        return clf.cache_bytes_
    if clf.model_kv_cache_ is None:
        return 0
    return sum(
        storage_bytes([*c.col_cache.kv.values(), *c.icl_cache.kv.values()], c.row_repr)
        for c in clf.model_kv_cache_.values()
    )


def _now() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def _selection_sha(estimator: AnchorClassifier) -> str:
    """Hash ordered K after timing, including the K used only to fit a full-blend readout."""
    ids = estimator.partition_ if isinstance(estimator, _FullBlendControl) else estimator.ids_
    return hashlib.sha256(np.asarray(ids.cpu(), dtype="<i8").tobytes()).hexdigest()


def _measure(
    args: argparse.Namespace, method: str, seed: int, xtr, ytr, xte,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """A second call separately tests reuse of the fitted model on the same query shape."""
    gc.collect()
    start_mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = _now()
        estimator = _new(method, args, seed)
        estimator.fit(xtr, ytr)
        t1 = _now()
        probs = estimator.predict_proba(xte)
        t2 = _now()
        peak = torch.cuda.max_memory_allocated() - start_mem
        second = estimator.predict_proba(xte)
        t3 = _now()
    engine = getattr(estimator, "engine_", estimator)
    n_views = sum(map(len, engine.ensemble_generator_.class_shuffles_.values()))
    slots = len(ytr) * n_views
    if isinstance(estimator, (AnchorClassifier, AnchorEnsembleClassifier, PartitionClassifier)):
        slots = estimator.support_slots_
    elif isinstance(estimator, SelectiveClassifier):
        slots = min(args.k, len(ytr)) * n_views
    if not np.isfinite(probs).all() or not np.isfinite(second).all():
        raise ValueError("Nonfinite prediction")
    stats = dict(
        fit_ms=(t1 - t0) * 1000, predict_ms=(t2 - t1) * 1000, cold_ms=(t2 - t0) * 1000,
        repeat_ms=(t3 - t2) * 1000, peak_mib=peak / 2**20, cache_mib=_storage(estimator) / 2**20,
        repeat_diff=np.max(np.abs(second - probs)), actual_views=n_views, support_slots=slots,
        contexts=getattr(estimator, "n_contexts_", n_views),
        probes=len(getattr(estimator, "probes_", ())),
        unique_support=getattr(estimator, "unique_support_", len(ytr) if not args.k else None),
    )
    if getattr(args, "trace_ids", False):
        stats["selection_sha"] = _selection_sha(estimator)
    return stats, probs, estimator.classes_


# ---- Matched, interleaved repetitions
def main() -> None:
    """Persist raw observations; do not hide costly or failed runs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--suite", choices=SUITES, default="longdev")
    p.add_argument("--k", type=int, default=4096)
    p.add_argument("--sampling", choices=("stratified", "cells", "conflict", "coverage", "cycle"), default="stratified")
    p.add_argument("--pool", action="store_true", help="Mix local evidence on the selective paths")
    p.add_argument("--pool_metric", choices=("angular", "l2", "nca"), default="angular")
    p.add_argument("--max_train", type=int, default=32768)
    p.add_argument("--min_train", type=int, default=10000)
    p.add_argument("--max_features", type=int, default=0)
    p.add_argument("--max_test", type=int, default=512)
    p.add_argument("--datasets", default="")
    p.add_argument("--n_estimators", type=int, default=2)
    p.add_argument("--n_splits", type=int, default=2)
    p.add_argument("--tabarena_repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample_seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fp32_columns", action="store_true", help="Full-precision columns for selective estimators.")
    p.add_argument("--dense_fp32_columns", action="store_true", help="Full-precision columns for dense baselines.")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--methods", nargs="+", default=["dense", "reader", "kv", "repr", "reader_cache"],
                       choices=METHODS)
    group.add_argument("--points", nargs="+", help="Interleave budgets, e.g. dense/2/0 compact/4/8192 regions/4/8192")
    args = p.parse_args()
    try:
        points = _points(args)
    except ValueError as exc:
        p.error(str(exc))
    if (not args.name or Path(args.name).name != args.name or args.name in (".", "..")
            or min(args.k, args.repeats, args.warmup) < 1 or not 0 <= args.shard < args.shards
            or (not args.pool and args.pool_metric != "angular")):
        p.error("Invalid configuration")
    args.max_train = args.max_train or None
    args.max_test = args.max_test or None
    dst = RESULTS / args.name
    dst.mkdir(parents=True, exist_ok=True)
    target = dst / f"real_{args.shard:02d}.csv"
    info = dict(args=vars(args), sha256=hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
                device=torch.cuda.get_device_name(), torch=torch.__version__)
    with target.with_suffix(".json").open("x") as fp:
        json.dump(info, fp, default=str, indent=2)
    rng = random.Random(5531 + args.shard)
    columns = ["dataset", "split", "n", "d", "q", "k", "method", "rep", "amp", "views", "sampling", "pool",
               "fit_ms", "predict_ms", "cold_ms", "repeat_ms", "peak_mib", "cache_mib", "repeat_diff",
               "uncached_diff", "auc", "logloss", "acc", "error", "fp32_columns", "pool_metric",
               "actual_views", "point", "contexts", "support_slots", "unique_support", "probes"]
    with target.open("x") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        for i, (name, split, xtr, ytr, xte, yte) in enumerate(iter_tables(args)):
            if args.suite not in ("longdev", "talent") and i % args.shards != args.shard:
                continue
            if args.datasets and name not in args.datasets.split(","):
                continue
            if args.max_features and xtr.shape[1] > args.max_features:
                continue
            if len(ytr) < args.min_train or not 2 <= len(np.unique(ytr)) <= 10:
                continue
            classes = np.unique(np.concatenate((ytr, yte)))
            seed = bench._seed(name, split, args.sample_seed)
            ref = {}
            failed = set()
            for rep in range(-args.warmup, args.repeats):
                order = list(points)
                if rep >= 0:
                    rng.shuffle(order)
                for point in order:
                    if point in failed:
                        continue
                    method, cfg = points[point]
                    selective = method.startswith(("reader", "compact")) or method in REGIONS or method in SINGLE
                    selective = selective or method in ANCHORS
                    if method in TILED:
                        selective = TILED[method][0] != 1 or method in SUBSETS
                    record = dict(dataset=name, split=split, n=len(ytr), d=xtr.shape[1], q=len(yte), k=cfg.k,
                                  method=method, point=point, rep=rep, amp=args.amp, views=cfg.n_estimators,
                                  sampling=cfg.sampling if selective else "",
                                  pool=cfg.pool and selective,
                                  pool_metric=cfg.pool_metric if cfg.pool and selective else "",
                                  fp32_columns=cfg.fp32_columns if selective else cfg.dense_fp32_columns)
                    try:
                        stats, probs, train_classes = _measure(cfg, method, seed, xtr, ytr, xte)
                        if method in ("dense", "reader", "compact", "regions") or (
                            method in SINGLE and not method.endswith("_cache")
                        ):
                            ref[method, cfg.n_estimators, cfg.k] = probs
                        if rep >= 0:
                            key = method.removesuffix("_cache") if method.endswith("_cache") else method
                            if key in ("kv", "repr"):
                                key = "dense"
                            anchor = ref.get((key, cfg.n_estimators, cfg.k))
                            diff = np.abs(anchor - probs).max() if anchor is not None else None
                            scores = bench.metrics(yte, train_classes, probs, classes)
                            writer.writerow(dict(**record, **stats, **scores, uncached_diff=diff))
                    except Exception as exc:
                        traceback.print_exc()
                        writer.writerow(dict(**record, error=f"{type(exc).__name__}: {exc}"[:320]))
                        failed.add(point)
                        torch.cuda.empty_cache()
                    fp.flush()
                print(f"{name} {split} rep={rep} failed={sorted(failed)}", flush=True)
    print(f"DONE shard={args.shard}", flush=True)


if __name__ == "__main__":
    main()
