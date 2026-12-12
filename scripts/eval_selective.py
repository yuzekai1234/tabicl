"""Paired, frozen-checkpoint evaluation of selective TabICL on A800-80G-8.

Usage from the deployed project root (one process per GPU, use a fresh run name):
    python scripts/eval_selective.py --name dev01 --suite val --ks 128 512 \
        --methods full subset shared cosine baked --max_train 8192 --max_test 128
    python scripts/eval_selective.py --name smoke01 --datasets adaprior --check --max_test 8

"subset" keeps preprocessing fixed but recomputes the column encoder from S.
"shared" uses exactly S with full-table column statistics. The logged compute times
are exploratory, as the encoder is shared and methods run sequentially. Measure
systems performance separately after warmup. No test labels reach the predictor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback
import warnings

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import eval_clf as bench
import _selective_splits as splits
from tabicl import TabICLClassifier
from tabicl._model import _selective as sel
from tabicl._model._active import cyclic_indices
from tabicl._model._evidence import VoteIndex
from tabicl._model._feature_reader import FeatureReader
from tabicl._model._rank_memory import RankMemory
from tabicl._model._metric import MetricMemory, fit_index
from tabicl._model._calibrated import CalibratedRead
from tabicl._model._budget import BudgetChoice, profile_budgets
from tabicl._model._fusion import EvidenceFusion
from tabicl._model._regions import Regions, region_logits
from tabicl._model._cluster_prompts import ClusterPrompts, centroid_weights
from tabicl._model._balanced_context import assignment, exchange_rows
from tabicl._model._partition import Partition, route_mass
from tabicl._model._context_router import ContextRouter

DATA = Path("/data/yzk/tableicl")
OFFICIAL = DATA / "checkpoints/official/tabicl-classifier-v2-20260212.ckpt"
RESULTS = Path("/data/yzk/tabicl/results/selective")
METHODS = [
    "full", "subset", "shared", "cosine", "baked", "mixed", "dual", "dual_mixed",
    "attn", "attn_mixed", "landmarks", "rotate",
    "pages", "pages_mixed", "dual_pages", "dual_pages_mixed",
    "blend", "blend_global", "blend_wide", "dual_blend", "dual_blend_global", "dual_blend_wide",
    "panel", "shuffle", "local_panel", "hybrid_panel",
    "reader_all", "reader_delta", "reader_hybrid", "reader_geometry",
    "reader_lift_ridge", "reader_lift_local", "reader_lift_matched",
    "reader_sketch_columns", "reader_sketch_cls", "reader_sketch_matched",
    "shared_vote", "shared_pool", "reader_vote", "reader_pool",
    "subset_gate", "reader_gate",
    "reader_query", "reader_support",
    "reader_static",
    "reader_unguided",
    "reader_unaligned",
    "cycle", "reader_cycle", "reader_cycle_pool",
    "reader_features", "reader_uniform",
    "reader_fusion", "reader_fusion_pool", "reader_fusion_delta", "reader_fusion_nca",
    "cycle_pool", "subset_pool", "subset_cycle", "subset_cycle_pool",
    "prefix1", "prefix2", "prefix4", "prefix6", "prefix8", "prefix10", "prefix11",
] + [f"transfer_{m}_{i}" for m in ("static", "class", "near", "same") for i in (0, 4, 6, 8)]
METHODS += [f"{prefix}_{rule}" for prefix in ("active", "reader", "reader_learned")
            for rule in ("cells", "coverage", "conflict")]
METHODS += [f"{prefix}_{rule}" for prefix in ("raw", "cal", "center")
            for rule in ("pages", "pages_mixed", "blend", "blend_global")]
RANK_RULES = {f"{m}_cycle_{r}": r for m in ("subset", "reader") for r in ("rank", "guided", "guided_raw")}
METRIC_RULES = {f"{m}_cycle_{r}": s for m in ("subset", "reader") for r, s in (("l2", 0), ("nca", 16))}
CALIBRATED = {f"{m}_cycle_{r}": r for m in ("subset", "reader") for r in ("scales", "trust", "capped")}
LOCAL_RULES = {*RANK_RULES, *METRIC_RULES, *CALIBRATED}
METHODS += sorted(LOCAL_RULES)
REGIONAL = {
    f"{base}_region{g}_{mode}": (base, g, mode)
    for base in ("compact", "encoded", "reader") for g in (2, 4, 8)
    for mode in ("uniform", "route", "nca", "plain", "plain_uniform", "plain_hard", "plain_shift", "plain_nca")
}
REGIONAL.update({
    "compact_region4_plain_center": ("compact", 4, "plain_center"),
    "compact_micp_center": ("compact", 4, "micp_center"),
    "compact_micp_full": ("compact", 4, "micp_full"),
    "compact_micp_uniform": ("compact", 4, "micp_uniform"),
})
REGIONAL.update({
    f"compact_region{g}_{kind}_{routing}": ("compact", g, f"{kind}_{routing}")
    for g in (2, 4, 8) for kind in ("plain", "exchange", "disjoint")
    for routing in ("assigned", "owner", "uniform") if kind != "plain" or routing == "assigned"
})
METHODS += list(REGIONAL)
PARTITIONS = {
    f"single{g}_{allocation}_{policy}": (g, allocation, policy)
    for g in (2, 4, 8, 16)
    for allocation in ("plain", "cover", "exchange")
    for policy in ("soft", "hard", "uniform", "top2", "mass90")
}
METHODS += list(PARTITIONS)
ROUTER_POLICIES = ("soft", "top2", "hard", "mass90")
for policy in ROUTER_POLICIES:
    regional = f"reader_router_regional_{policy}"
    single = f"reader_router_single_{policy}"
    REGIONAL[regional] = ("compact", 4, "plain_router_" + policy)
    PARTITIONS[single] = (4, "plain", policy)
    METHODS += [regional, single]


# ---- Clock and run identity
def _clock() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def _record_config(args: argparse.Namespace, out: Path) -> None:
    files = [Path(__file__), Path(sel.__file__), Path(bench.__file__), Path(splits.__file__), args.ckpt]
    files.extend(sorted(Path(sel.__file__).parent.glob("_*.py")))
    info = {
        "args": vars(args),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    target = out.with_suffix(".json")
    with target.open("x", encoding="utf8") as fp:
        json.dump(info, fp, indent=2, default=str)


# ---- One table, matched views and supports
def _subset(
    clf: TabICLClassifier, x: Tensor, y: Tensor, ids: Tensor
) -> sel.RowMemory:
    return sel.RowMemory.encode(
        clf.model_, torch.cat((x[ids], x[len(y) :])), y[ids], clf.inference_config_, clf.n_classes_
    )


@torch.no_grad()
def _predict(
    clf: TabICLClassifier,
    x_test: pd.DataFrame,
    args: argparse.Namespace,
    seed: int,
) -> tuple[dict, dict, dict]:
    """Match sklearn's no_grad mode. inference_mode changes CUDA AMP rounding in the column encoder."""
    started = _clock()
    x_test = clf.X_encoder_.transform(x_test)
    generator = clf.ensemble_generator_
    transformed = generator.transform(x_test, mode="both")
    prep = _clock() - started
    tasks = [(m, k) for m in args.methods for k in ([0] if m == "full" else args.ks)]
    outputs = {task: [] for task in tasks}
    elapsed = dict.fromkeys(tasks, 0.0)
    errors = {}
    encoding, n_views = 0.0, 0
    budgets, pilot_sec = {}, 0.0
    total_views = sum(len(pair[0]) for pair in transformed.values())
    regions, contexts, routing, assigned = {}, {}, {}, {}
    partitions, learned_mass = {}, {}
    for key, (xs, ys) in transformed.items():
        for x_view, y_view, shuffle in zip(xs, ys, generator.class_shuffles_[key]):
            x = torch.as_tensor(x_view, device=clf.device_, dtype=torch.float32)
            y = torch.as_tensor(y_view, device=clf.device_, dtype=torch.float32)
            n_views += 1
            view_seed = bench._seed(seed, n_views) if args.vary_view_seed else seed
            if n_views == 1:
                if args.adaptive_budget:
                    started = _clock()
                    budgets = profile_budgets(x[:len(y)], y.long(), clf.n_classes_, args.ks, seed, args.n_estimators)
                    pilot_sec = _clock() - started
                else:
                    budgets = {k: BudgetChoice(min(k, len(y))) for k in args.ks}
                budgets[0] = BudgetChoice(len(y))
            start = _clock()
            probes = None
            if any(m.startswith("cal_") for m in args.methods):
                probes = sel.stratified_indices(y.long(), min(args.probe_count, len(y)), view_seed)
            memory = sel.RowMemory.encode(
                clf.model_, x, y, clf.inference_config_, clf.n_classes_,
                query_keys=any(m.startswith("dual") for m in args.methods),
                probe_ids=probes,
            )
            encoding += _clock() - start
            # The region controls intentionally reuse identical deep logits.
            # Time independent estimator calls elsewhere; these are quality ablations.
            regional_logits = {}
            regional_votes = None
            for task in tasks:
                if task in errors:
                    continue
                method, cap = task
                k = budgets[cap].active if cap else 0
                try:
                    start = _clock()
                    chosen = memory
                    base_method = method
                    if method in ("reader_sketch_columns", "reader_sketch_cls") and k < len(y):
                        from tabicl._model._column_memory import column_memory

                        ids = sel.stratified_indices(memory.labels, k, view_seed)
                        chosen = column_memory(
                            clf.model_, x, y, ids, clf.inference_config_, clf.n_classes_,
                            method.removeprefix("reader_sketch_"),
                        )
                        base_method = "reader_delta"
                    if method.startswith("subset") and k < len(y):
                        idx = (cyclic_indices(memory.labels, k, seed, n_views - 1) if "cycle" in method
                               else sel.stratified_indices(memory.labels, k, view_seed))
                        chosen = _subset(clf, x, y, idx)
                        base_method = "full"
                    if method in LOCAL_RULES and method.startswith("reader_"):
                        base_method = "reader_cycle"
                    if method == "cycle_pool":
                        base_method = "cycle"
                    if method in PARTITIONS and k < len(y):
                        groups, allocation, policy = PARTITIONS[method]
                        ident = (groups, allocation, k)
                        if ident not in partitions:
                            partition = Partition.fit(x[:len(y)], y, clf.n_classes_, groups, k, seed, allocation)
                            logits = partition.candidates(clf.model_, x, y, clf.inference_config_, clf.n_classes_)
                            mass = partition.layout.weights(x[len(y):])
                            partitions[ident] = (partition, logits, mass)
                        partition, logits, mass = partitions[ident]
                        if method.startswith("reader_router_single_"):
                            if ident not in learned_mass:
                                learned_mass[ident] = args.reader(partition.layout, partition.ids, x[len(y):])
                            mass = learned_mass[ident]
                        weights = route_mass(mass, policy)
                        pred = (logits * weights.unsqueeze(2)).sum(1)
                        routing[task] = dict(
                            unique_support=int(partition.ids.unique().numel()),
                            support_slots=int(partition.ids.numel()),
                            contexts=groups,
                            route_max=float(weights.amax(1).mean()),
                            effective_views=float(weights.square().sum(1).reciprocal().mean()),
                            active_queries=float((weights > 0).float().sum(1).mean()),
                        )
                    elif method in REGIONAL and k < len(y):
                        base, groups, mode = REGIONAL[method]
                        micp = mode.startswith("micp")
                        learned = not (micp or mode.startswith(("plain", "exchange", "disjoint")))
                        layout_key = (groups, learned, micp)
                        if layout_key not in regions:
                            if n_views != 1:
                                raise RuntimeError("The routing map requires the original preprocessing view")
                            if micp:
                                if groups != total_views:
                                    raise ValueError("Use exactly one view for each MICP cluster")
                                plan = ClusterPrompts.fit(x[:len(y)], y.long(), clf.n_classes_, groups, seed)
                                layout, centers = plan.layout, plan.centers
                            else:
                                plan = Regions.fit(
                                    x[:len(y)], y.long(), clf.n_classes_, groups, total_views, seed, learned
                                )
                                layout, centers = plan, None
                            regions[layout_key] = (
                                plan, layout.weights(x[len(y):]), centroid_weights(layout, x[len(y):], centers)
                            )
                        plan, weights, center = regions[layout_key]
                        allocation = mode.split("_")[0] if mode.startswith(("exchange", "disjoint")) else "plain"
                        ck = (layout_key, allocation, k)
                        if ck not in contexts:
                            if allocation == "plain":
                                contexts[ck] = plan.select(k)
                            else:
                                contexts[ck] = exchange_rows(plan, k, 0.125 if allocation == "exchange" else 0.)
                        ids = contexts[ck][n_views - 1]
                        if (base, ck) not in regional_logits:
                            regional_logits[base, ck] = region_logits(
                                clf.model_, memory, args.reader, x, y, ids, clf.inference_config_, clf.n_classes_,
                                base, False, seed, n_views - 1,
                            )
                        pred = regional_logits[base, ck]
                        if mode in ("nca", "plain_nca"):
                            if regional_votes is None:
                                bank = fit_index(x[:len(y)], y, clf.n_classes_, "nca", seed, n_views - 1)
                                regional_votes = bank.lookup(x[len(y):])
                                del bank
                            pred = regional_votes.combine(pred, "pool")
                        if mode.startswith("plain_router_"):
                            if ck not in learned_mass:
                                if n_views != 1:
                                    raise ValueError("Expected routing on the first preprocessing view")
                                learned_mass[ck] = args.reader(plan, contexts[ck], x[len(y):])
                            weights = route_mass(learned_mass[ck], mode.removeprefix("plain_router_"))
                        elif mode.endswith("_assigned"):
                            if ck not in assigned:
                                membership = assignment(plan, contexts[ck])
                                assigned[ck] = plan.weights(x[len(y):], membership=membership)
                            weights = assigned[ck]
                        elif mode == "uniform" or mode.endswith("_uniform"):
                            weights = torch.full_like(weights, 1 / total_views)
                        elif mode in ("micp_center", "plain_center"):
                            weights = center
                        elif mode == "plain_shift":
                            # Negative control: route to the next region, with
                            # the same per-query weight distribution and logits.
                            weights = weights.roll(1, dims=1)
                        elif mode == "plain_hard":
                            winners = weights == weights.amax(1, keepdim=True)
                            weights = winners.float() / winners.sum(1, keepdim=True)
                        if n_views == 1:
                            selected = contexts[ck]
                            routing[task] = dict(
                                unique_support=int(selected.unique().numel()),
                                support_slots=int(selected.numel()),
                                contexts=total_views,
                                route_max=float(weights.amax(1).mean()),
                                effective_views=float(weights.square().sum(1).reciprocal().mean()),
                                active_queries=float((weights > 0).float().sum(1).mean()),
                            )
                        # Compensate for averaging over the V views below.
                        pred = pred * weights[:, n_views - 1:n_views] * total_views
                    elif method.startswith("reader_fusion") and k < len(y):
                        ids = cyclic_indices(memory.labels, k, seed, n_views - 1)
                        only = {"reader_fusion_pool": "pool", "reader_fusion_delta": "delta"}.get(method, "both")
                        pred = args.reader.logits(
                            clf.model_, x, y, ids, clf.inference_config_, clf.n_classes_, view_seed,
                            nca=method == "reader_fusion_nca", only=only, temperature=clf.softmax_temperature,
                        )
                    elif method == "reader_sketch_matched" and k < len(y):
                        from tabicl._model._column_memory import matched_column_logits

                        ids = sel.stratified_indices(memory.labels, k, view_seed)
                        pred = matched_column_logits(
                            clf.model_, args.reader, x, y, ids, clf.inference_config_, clf.n_classes_,
                        )
                    elif method in ("reader_features", "reader_uniform") and k < len(y):
                        pred = args.reader.logits(
                            clf.model_, x, y, clf.inference_config_, clf.n_classes_, k, view_seed,
                            uniform=method == "reader_uniform",
                        )
                    elif method in ("subset_gate", "reader_gate") and k < len(y):
                        from tabicl._model._gate import gated_logits

                        pred = gated_logits(
                            clf.model_, args.reader if method == "reader_gate" else None, x, y,
                            clf.inference_config_, clf.n_classes_, k, view_seed, clf.softmax_temperature,
                        )
                    elif method.startswith("reader_lift_") and k < len(y):
                        from tabicl._model._lift import lifted_logits

                        pred = lifted_logits(
                            clf.model_, args.reader, x, y, clf.inference_config_, clf.n_classes_, k, view_seed,
                            method.removeprefix("reader_lift_"),
                        )
                    else:
                        with torch.autocast("cuda", enabled=args.amp):
                            pred = sel.predict_rows(
                                clf.model_.icl_predictor, chosen, base_method,
                                max(k, 1), view_seed, args.batch_tokens, args.reader,
                                view=n_views - 1, cycle_seed=seed,
                            )
                        if method in ("cycle_pool", "subset_pool", "subset_cycle_pool") and k < len(y):
                            bank = VoteIndex.fit(x[:len(y)], y, clf.n_classes_)
                            pred = bank.lookup(x[len(y):]).combine(pred, "pool")
                            del bank
                        if method in RANK_RULES and k < len(y):
                            bank = RankMemory.fit(x[:len(y)], y, clf.n_classes_, view_seed, RANK_RULES[method])
                            pred = bank.lookup(x[len(y):]).combine(pred, "pool")
                            del bank
                        if method in METRIC_RULES and k < len(y):
                            bank = MetricMemory.fit(x[:len(y)], y, clf.n_classes_, view_seed, METRIC_RULES[method])
                            pred = bank.lookup(x[len(y):]).combine(pred, "pool")
                            del bank
                        if method in CALIBRATED and k < len(y):
                            bank = CalibratedRead.fit(x[:len(y)], y, clf.n_classes_, view_seed)
                            pred = bank.combine(pred, x[len(y):], CALIBRATED[method], clf.softmax_temperature)
                            del bank
                    elapsed[task] += _clock() - start
                    out = pred.cpu().numpy()[:, shuffle]
                    if not np.isfinite(out).all():
                        raise ValueError("nonfinite logits")
                    outputs[task].append(out)
                    del pred, chosen
                except Exception as exc:
                    traceback.print_exc()
                    errors[task] = f"{type(exc).__name__}: {exc}"[:350]
                    torch.cuda.empty_cache()
            del memory

    if not n_views:
        raise RuntimeError("No estimator views.")
    overhead = dict(prep_sec=prep, encode_sec=encoding, views=n_views)
    probabilities = {}
    for task in outputs:
        if task not in errors:
            logits = np.mean(outputs[task], axis=0)
            p = clf.softmax(logits, axis=-1, temperature=clf.softmax_temperature)
            probabilities[task] = p / p.sum(axis=-1, keepdims=True)
    stats = {}
    for task, t in elapsed.items():
        method, cap = task
        choice = budgets[cap]
        stats[task] = dict(overhead, read_sec=t, planned_k=choice.active,
                           pilot_sec=pilot_sec if cap else 0, pilot_probes=choice.probes,
                           pilot_skill=choice.skill, pilot_missed=choice.missed, pilot_se=choice.stderr,
                           **routing.get(task, {}))
    return probabilities, stats, errors


def _evaluate(args: argparse.Namespace, out: Path) -> None:
    keep = args.datasets.split(",") if args.datasets else None
    index = 0
    for name, split, xtr, ytr, xte, yte in splits.iter_tables(args):
        if keep and name not in keep:
            continue
        if args.first_fold and str(split) not in ("0", "r0f0"):
            continue
        if len(ytr) < args.min_train or (args.max_features and xtr.shape[1] > args.max_features):
            continue
        if not 2 <= len(np.unique(ytr)) <= 10:
            continue
        index += 1
        if args.suite not in ("longdev", "talent") and (index - 1) % args.shards != args.shard:
            continue
        started = _clock()
        classes = np.unique(np.concatenate((ytr, yte)))
        seed = bench._seed(name, split, args.sample_seed)
        base = dict(
            suite=args.suite, dataset=name, split=split, n_train=len(ytr), n_test=len(yte),
            n_feat=xtr.shape[1], n_class=len(classes), sample_seed=args.sample_seed,
        )
        print(f"{name} {split}: {len(ytr)}+{len(yte)} x {xtr.shape[1]}", flush=True)
        records = []
        try:
            clf = TabICLClassifier(
                model_path=args.ckpt,
                allow_auto_download=False,
                n_estimators=args.n_estimators,
                device="cuda:0",
                random_state=args.seed,
                use_amp=args.amp,
                use_fa3=False,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(xtr, ytr)
                fit_sec = _clock() - started
                proba, times, errors = _predict(clf, xte, args, seed)
                if args.check:
                    diff = np.max(np.abs(clf.predict_proba(xte) - proba["full", 0]))
                    print(f"  full vs sklearn max abs diff={diff:.8g}", flush=True)
                    if not diff <= (0.005 if args.amp else 0.0001):
                        raise AssertionError(f"Full-context parity failed: {diff}")
            for (method, k), steps in times.items():
                err = errors.get((method, k), "")
                metrics = {} if err else bench.metrics(yte, clf.classes_, proba[method, k], classes)
                records.append(dict(base, method=method, k=k, fit_sec=fit_sec, **steps, **metrics, error=err))
            del clf
        except Exception as exc:
            if args.check:
                raise
            traceback.print_exc()
            records = [dict(base, method="failed", error=f"{type(exc).__name__}: {exc}"[:350])]
            torch.cuda.empty_cache()
        columns = [*base, "method", "k", "fit_sec", "prep_sec", "views", "encode_sec", "read_sec",
                   "acc", "auc", "logloss", "error", "planned_k", "pilot_sec", "pilot_probes",
                   "pilot_skill", "pilot_missed", "pilot_se", "unique_support", "support_slots",
                   "route_max", "effective_views", "contexts", "active_queries"]
        pd.DataFrame(records, columns=columns).to_csv(out, mode="a", index=False, header=not out.exists())
        print(f"  {_clock() - started:.2f}s, errors={sum(bool(r['error']) for r in records)}", flush=True)
    print(f"DONE shard={args.shard} eligible={index}", flush=True)


# ---- Command line
def main() -> None:
    """Parse the experiment definition and create a new immutable result shard."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--suite", choices=splits.SUITES, default="val")
    p.add_argument("--ckpt", type=Path, default=OFFICIAL)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["full", "shared", "pages_mixed"])
    p.add_argument("--ks", nargs="+", type=int, default=[128, 512])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample_seed", type=int, default=0)
    p.add_argument("--vary_view_seed", action="store_true", help="Sample different supports per ensemble view.")
    p.add_argument("--adaptive_budget", action="store_true",
                   help="Use a support-only neighborhood pilot to choose K within each requested cap.")
    p.add_argument("--n_estimators", type=int, default=1)
    p.add_argument("--n_splits", type=int, default=2)
    p.add_argument("--tabarena_repeats", type=int, default=1)
    p.add_argument("--first_fold", action="store_true")
    p.add_argument("--min_train", type=int, default=513)
    p.add_argument("--max_train", type=int, default=8192, help="0 uses the native suite size.")
    p.add_argument("--max_test", type=int, default=128, help="0 uses all queries.")
    p.add_argument("--max_features", type=int, default=0)
    p.add_argument("--datasets", default="")
    p.add_argument("--batch_tokens", type=int, default=32768)
    p.add_argument("--probe_count", type=int, default=256, help="Support pairs for calibrated retrieval keys.")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if not 0 <= args.shard < args.shards or min(args.ks + [args.batch_tokens, args.n_estimators]) < 1:
        p.error("Invalid shard or budget.")
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        p.error("Use a single directory name.")
    if args.check and "full" not in args.methods:
        p.error("--check requires full")
    if set(args.methods).intersection(PARTITIONS) and args.n_estimators != 1:
        p.error("Single preprocessing experiments require exactly one estimator")
    eligible = {"full", "shared", "reader_delta", "cycle", "reader_cycle", "reader_cycle_pool",
                "subset_cycle", "subset_cycle_pool", *LOCAL_RULES}
    if args.adaptive_budget and not set(args.methods) <= eligible:
        p.error("Only fixed per-view deep budgets support the adaptive pilot")
    if len(set(args.ks)) != len(args.ks) or len(set(args.methods)) != len(args.methods):
        p.error("Repeated method or context budget.")
    args.max_train = args.max_train or None
    args.max_test = args.max_test or None
    out = RESULTS / args.name / f"{args.suite}_{args.shard:02d}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    _record_config(args, out)
    args.reader = None
    if any(m.startswith("reader_") for m in args.methods):
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        data = ckpt["reader"]
        mode = ckpt["selective"]["mode"]
        reader_types = {"reader_features": FeatureReader, "reader_fusion": EvidenceFusion,
                        "reader_router": ContextRouter}
        reader_type = reader_types.get(mode, sel.ResidualReader)
        for m in args.methods:
            if not m.startswith("reader_"):
                continue
            expected = (ContextRouter if m.startswith("reader_router_") else
                        FeatureReader if m in ("reader_features", "reader_uniform")
                        else EvidenceFusion if m.startswith("reader_fusion") else sel.ResidualReader)
            if expected is not reader_type:
                p.error("Requested methods do not match the reader architecture")
        args.reader = reader_type(**data["config"])
        args.reader.load_state_dict(data["state_dict"])
        args.reader.cuda().eval()
    _evaluate(args, out)


if __name__ == "__main__":
    main()
