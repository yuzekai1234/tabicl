"""Evaluate single-view routing rules on paired development inputs.

Usage (A800, eight devices, validation data only):
    GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a62_cuts \
        --profiles 2/90 4/75 4/100 --sample_seeds 17 71 209 \
        --strategies cover retain evidence prior separate

Metrics use the same unpermuted view and class order as dense/1/0.
Context logits are reused across routing policies, so elapsed times from
this script must not be compared with the official estimator. The paired
summary treats each dataset as one unit irrespective of seed count.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import eval_clf as bench
from _selective_splits import LONGDEV, iter_tables
from benchmark_selective_scale import _reliability
from eval_selective import OFFICIAL, RESULTS
from tabicl import TabICLClassifier
from tabicl._model._neighborhood_cut import RULES, neighborhood_partition
from tabicl._model._partition import Partition, route_mass
from tabicl._model._partition_plan import GATES, build_partition
from tabicl._model._query_messages import MESSAGES, message_candidates
from tabicl._model._tiled_context import tiled_logits
from tabicl._model._support_value import THINNING, thin_partition
from tabicl._model._rare_allocation import reserve_rare
from tabicl._model._axis_regions import AXIS_RULES, axis_partition


# ---- Policies
COMBINED = tuple(f"{cut}_value" for cut in RULES)
GUIDED = {f"{gate}_{how}": (gate, how) for gate in GATES for how in ("value", "regional", "matched")}
STRATEGIES = ("cover", *RULES, *THINNING, *AXIS_RULES, *COMBINED, *GUIDED)
RARE_RULES = ("rare_local", "rare_double", "rare_all")
POLICIES = ("soft", "top2", "hard", "uniform", "mass90")
ROOT = Path(__file__).resolve().parents[1]
LOGS = Path("/data/yzk/tabicl/logs/selective")
STATS = ["auc", "acc", "logloss", "brier", "ece", "tail_logloss"]
PROFILE = ["n", "q", "d", "classes", "k", "groups", "coverage", "fraction", "route_max", "visits", "shift"]


def _layout(
    strategy: str, x: Tensor, y: Tensor, classes: int, groups: int, k: int, seed: int,
) -> Partition:
    if strategy == "cover":
        return Partition.fit(x, y, classes, groups, k, seed, "cover")
    if strategy in RULES:
        return neighborhood_partition(x, y, classes, groups, k, seed, strategy)
    if strategy in THINNING:
        return thin_partition(Partition.fit(x, y, classes, groups, k, seed, "cover"), strategy)
    if strategy in AXIS_RULES:
        return axis_partition(x, y, classes, groups, k, seed, strategy)
    if strategy in GUIDED:
        return build_partition(x, y, classes, groups, k, seed, "cover", *GUIDED[strategy])
    if strategy in COMBINED:
        layout = neighborhood_partition(x, y, classes, groups, k, seed, strategy.removesuffix("_value"))
        return thin_partition(layout, "value") if groups * k < len(x) else layout
    raise ValueError("Unknown partition strategy")


def _context_scores(args: argparse.Namespace, clf: TabICLClassifier, x: Tensor, y: Tensor, plan: Partition) -> Tensor:
    """Use a bounded direct encoder or the upstream memory manager."""
    if args.tiled:
        return torch.stack([
            tiled_logits(
                clf.model_, torch.cat((x[ids], x[len(y):]))[None], y[ids][None], clf.inference_config_,
                clf.n_classes_, "fp32",
            )[0]
            for ids in plan.ids
        ], dim=1)
    return plan.candidates(clf.model_, x, y, clf.inference_config_, clf.n_classes_)


def _experts(
    args: argparse.Namespace, clf: TabICLClassifier, x: Tensor, y: Tensor, plan: Partition, strategy: str,
    shared: dict[tuple, Tensor] | None = None, mass: Tensor | None = None,
):
    """Pair changed prevalence with corrected and uncorrected logits from identical experts."""
    c = clf.n_classes_
    if args.messages:
        scores = message_candidates(clf.model_, clf.inference_config_, x, y, plan, mass, c)
        for name, score in scores.items():
            yield name, plan, score
        return
    if not args.rare:
        if shared is None:
            yield strategy, plan, _context_scores(args, clf, x, y, plan)
        else:
            # The cache is scoped to exactly one (model, table, query set).
            # Route weights are always recomputed on the actual plan.
            key = (tuple(plan.ids.shape), plan.ids.cpu().numpy().tobytes())
            if key not in shared:
                shared[key] = _context_scores(args, clf, x, y, plan)
            yield strategy, plan, shared[key]
        return
    cache = []
    for variant, copies in zip(("cover", *RARE_RULES), (0, 1, 2, plan.layout.groups)):
        adjusted = reserve_rare(plan, copies) if copies else None
        choice = adjusted.plan if adjusted is not None else plan
        logits = next((v for ids, v in cache if torch.equal(ids, choice.ids)), None)
        if logits is None:
            logits = _context_scores(args, clf, x, y, choice)
            cache.append((choice.ids, logits))
        yield variant, choice, logits
        if adjusted is not None:
            yield variant + "_correct", choice, logits + clf.softmax_temperature * adjusted.adjustment


@torch.no_grad()
def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]):
    """Infer with no access to validation labels. Reuse full logits within a table."""
    name, split, xtr, ytr, xte = batch
    clf = TabICLClassifier(
        model_path=OFFICIAL, allow_auto_download=False, n_estimators=1, device="cuda:0",
        random_state=args.seed, use_amp=args.amp, use_fa3=False,
        inference_config={"COL_CONFIG": {"use_amp": False}} if args.amp else None,
    ).fit(xtr, ytr)
    g = clf.ensemble_generator_
    views = g.transform(clf.X_encoder_.transform(xte), mode="both")
    (key, (xs, ys)), = views.items()
    shuffle = np.asarray(g.class_shuffles_[key][0])
    x = torch.as_tensor(xs[0], device=clf.device_, dtype=torch.float32)
    y = torch.as_tensor(ys[0], device=clf.device_, dtype=torch.float32)
    n, c = len(y), clf.n_classes_
    overall = torch.bincount(y.long(), minlength=c) / n
    base = dict(dataset=name, split=split, n=n, d=xtr.shape[1], q=len(xte), classes=c)
    print(name, split, f"{n}+{len(xte)} x {xtr.shape[1]}", flush=True)
    if args.sample_seeds[0] in trials:
        dense = clf.predict_proba(xte)
        if args.save_scores:
            with (RESULTS / args.name / f"{name}_{split}_dense.npz").open("xb") as fp:
                np.savez(fp, probabilities=dense, classes=np.asarray(clf.classes_, dtype=str))
        yield base | dict(strategy="dense", policy="dense", groups=1, k=n, trial=-1, profile="full",
                          coverage=1., fraction=1., route_max=1., visits=1., shift=0.), dense, clf.classes_
    jobs = list(itertools.product(args.profiles, trials, args.strategies))
    random.Random(bench._seed(name, split, "jobs")).shuffle(jobs)
    shared = {} if args.reuse_contexts else None
    for profile, trial, strategy in jobs:
        groups, percent = map(int, profile.split("/"))
        k = math.ceil(n * percent / (100 * groups))
        seed = bench._seed(name, split, trial)
        plan = _layout(strategy, x[:n], y, c, groups, k, seed)
        if (plan.ids.shape != (groups, k) or len(plan.layout.owner) != n
                or (plan.ids.sort(1).values.diff(dim=1) == 0).any()):
            raise ValueError("Unexpected budget or repeated within-context support")
        mass = plan.layout.weights(x[n:])
        for variant, active, logits in _experts(args, clf, x, y, plan, strategy, shared, mass):
            counts = torch.stack([torch.bincount(y[i].long(), minlength=c) for i in active.ids])
            if args.save_scores:
                filename = f"{name}_{split}_{trial}_{groups}_{percent}_{variant}.npz"
                with (RESULTS / args.name / filename).open("xb") as fp:
                    # Store only development scores and aggregate counts. No query labels,
                    # support records or identifying features enter this archive.
                    np.savez(
                        fp, logits=logits.cpu().numpy()[:, :, shuffle], mass=mass.cpu().numpy(),
                        counts=counts.cpu().numpy()[:, shuffle], prior=overall.cpu().numpy()[shuffle],
                        temperature=clf.softmax_temperature, layout=type(plan.layout).__name__,
                    )
            shift = (counts / k - overall).abs().sum(1).mean() * 0.5
            info = base | dict(strategy=variant, groups=groups, k=k, trial=trial, profile=profile,
                               fraction=k * groups / n, coverage=active.ids.unique().numel() / n, shift=float(shift))
            for policy in args.policies:
                weights = route_mass(mass, policy)
                raw = logits if args.messages else (weights.unsqueeze(-1) * logits).sum(1)
                values = raw.cpu().numpy()[:, shuffle]
                prediction = clf.softmax(values, axis=-1, temperature=clf.softmax_temperature)
                stats = info | dict(policy=policy, route_max=float(weights.amax(1).mean()),
                                    visits=float((weights > 0).float().sum(1).mean()))
                yield stats, prediction / prediction.sum(1, keepdims=True), clf.classes_
        print(name, trial, profile, strategy, flush=True)
    del clf


def _assign(args: argparse.Namespace, dst: Path):
    """Claim independent table and seed pairs. A failed worker invalidates the entire run."""
    if args.suite == "val":
        names = args.datasets.split(",")
        keep = set(names[args.shard::args.shards])
        for item in iter_tables(args):
            if item[0] in keep:
                yield item, args.sample_seeds
        return
    if not args.balance_jobs:
        for item in iter_tables(args):
            yield item, args.sample_seeds
        return
    # Schedule the most expensive table first, independent of model predictions.
    names = list(LONGDEV) if not args.datasets else args.datasets.split(",")
    names.sort(key=lambda n: (n != "volkert", n))
    for j, (name, seed) in enumerate(itertools.product(names, args.sample_seeds)):
        try:
            with (dst / f"claim_{j:04d}").open("x") as fp:
                fp.write(f"{name} {seed} {args.shard}\n")
        except FileExistsError:
            continue
        config = argparse.Namespace(**vars(args))
        config.datasets, config.shard, config.shards = name, 0, 1
        item, = iter_tables(config)
        yield item, [seed]


def _evaluate(
    args: argparse.Namespace,
    outputs: Callable = _outputs,
    sources: tuple[Path, ...] = (),
) -> None:
    dst = RESULTS / args.name
    dst.mkdir(parents=True, exist_ok=True)
    target = dst / f"study_{args.shard:02d}.csv"
    scripts = [Path(__file__), ROOT / "scripts/benchmark_selective_scale.py",
               ROOT / "scripts/_selective_splits.py", Path(bench.__file__), OFFICIAL]
    scripts += [*sources, *sorted((ROOT / "src/tabicl/_model").glob("*.py"))]
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts}
    with target.with_suffix(".json").open("x") as fp:
        json.dump(dict(args=vars(args), hashes=hashes, gpu=torch.cuda.get_device_name()), fp, indent=2)
    fields = ["dataset", "split", "profile", "trial", "strategy", "policy", *PROFILE, *STATS, "tail_count"]
    with target.open("x", newline="") as fp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for batch, trials in _assign(args, dst):
            ytr, yte = batch[3], batch[-1]
            vocabulary = np.unique(np.concatenate([ytr, yte]))
            for meta, pred, classes in outputs(args, batch[:-1], trials):
                if (not np.isfinite(pred).all() or not np.allclose(pred.sum(1), 1, atol=2e-5)
                        or (pred < 0).any()):
                    raise ValueError("Invalid probabilities")
                measures = bench.metrics(yte, classes, pred, vocabulary)
                diagnostics = _reliability(ytr, yte, classes, pred)
                writer.writerow(dict(**meta, **measures, **diagnostics))
                fp.flush()
    print(f"DONE shard={args.shard}", flush=True)


# ---- Paired development summaries
def _validate(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Score a complete point grid against both global and same-budget controls."""
    data = df[df.profile != "full"].copy()
    dense = df[df.profile == "full"]
    grid = ["profile", "trial", "strategy", "policy"]
    table = ["dataset", "split"]
    strategies = list(MESSAGES) if spec.get("messages") else list(spec["strategies"])
    if spec.get("rare"):
        strategies += list(RARE_RULES) + [s + "_correct" for s in RARE_RULES]
    names = set(spec["datasets"].split(",")) if spec["datasets"] else set(LONGDEV)
    if set(df.dataset) != names:
        raise ValueError("Missing development tasks")
    if spec.get("suite") == "val" and any(
        set(part.split) != set(range(spec["n_splits"])) for _, part in dense.groupby("dataset")
    ):
        raise ValueError("Missing development fold")
    required = set(itertools.product(spec["profiles"], spec["sample_seeds"], strategies, spec["policies"]))
    if (not len(dense) or dense.duplicated(table).any() or data.duplicated(table + grid).any()
            or len(data) != len(dense) * len(required)
            or not np.isfinite(df[PROFILE + STATS[:-1]]).all().all()
            or not np.isfinite(df.loc[df.tail_count > 0, "tail_logloss"]).all()
            or df[table + ["n", "q", "d", "classes", "tail_count"]].drop_duplicates().duplicated(table).any()):
        raise ValueError("Invalid, missing or repeated metrics")
    for _, part in data.groupby(table):
        if set(part[grid].itertuples(index=False, name=None)) != required:
            raise ValueError("Missing configurations")
    if (set(data.dataset) != set(dense.dataset) or not np.allclose(data.fraction, data.k * data.groups / data.n)):
        raise ValueError("Invalid budget or missing reference")
    key = table + ["profile", "trial", "policy"]
    base = data[data.strategy == strategies[0]]
    for prefix, ref, index in (("d_", dense, table), ("vs_", base, key)):
        paired = data.join(ref.set_index(index)[STATS].add_prefix("ref_"), on=index, validate="many_to_one")
        if paired.ref_auc.isna().any():
            raise ValueError("Missing paired reference")
        for metric in STATS:
            data[prefix + metric] = (paired[metric] - paired["ref_" + metric]) * (100 if metric in ("auc", "acc") else 1)
    return data


def _summarize(name: str, out: str) -> None:
    """Use validation inputs only. Require matching code hashes and sample assignments."""
    if (LOGS / name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete experiment")
    root = RESULTS / name
    paths = sorted(root.glob("study_*.csv"))
    metadata = [json.loads(p.with_suffix(".json").read_text()) for p in paths]
    spec = metadata[0]["args"]
    for i, m in enumerate(metadata):
        if (m["args"] != dict(spec, shard=i) or m["hashes"] != metadata[0]["hashes"]
                or spec["shards"] != len(paths)):
            raise ValueError("Missing or incompatible shards")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    data = _validate(df, spec)
    keys = ["profile", "strategy", "policy"]
    nums = PROFILE + STATS + ["d_" + s for s in STATS] + ["vs_" + s for s in STATS]
    tables = data.groupby([*keys, "dataset"], as_index=False)[nums].mean()
    trials = data.groupby([*keys, "trial"], as_index=False)[nums].mean()
    summary = []
    for cfg, rows in tables.groupby(keys):
        mean = rows[nums].mean().to_dict()
        rng = np.random.default_rng(61537)
        idx = rng.integers(len(rows), size=(20000, len(rows)))
        for col in ("d_auc", "d_logloss", "vs_auc", "vs_logloss"):
            draws = rows[col].to_numpy()[idx].mean(1)
            mean[col + "_lo"], mean[col + "_hi"] = np.quantile(draws, [.025, .975])
        summary.append(dict(**dict(zip(keys, cfg)), **mean, tables=len(rows),
                            worst=rows.loc[rows.d_auc.idxmin(), "dataset"], worst_pp=rows.d_auc.min(),
                            wins=int((rows.vs_auc > 0).sum())))
    dst = RESULTS / out
    dst.mkdir(exist_ok=False)
    for stem, frame in (("summary", pd.DataFrame(summary)), ("tables", tables), ("seeds", trials), ("pairs", data)):
        frame.to_csv(dst / f"{stem}.csv", index=False, mode="x")
    print(f"Saved {len(data)} pairs and {len(tables)} table results under {dst}")


# ---- Command line
def main() -> None:
    """Run one inference shard, or reduce completed shards using --summary."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary", help="Summarize a completed run in a fresh directory")
    p.add_argument("--profiles", nargs="+", default=["4/100"])
    p.add_argument("--strategies", choices=STRATEGIES, nargs="+", default=["cover", *RULES])
    p.add_argument("--policies", choices=POLICIES, nargs="+", default=["soft", "top2"])
    p.add_argument("--sample_seeds", nargs="+", type=int, default=[17, 71, 209])
    p.add_argument("--rare", action="store_true", help="Reserve context space for classes below 5% support")
    p.add_argument("--balance_jobs", action="store_true", help="Assign complete table and trial pairs to free GPUs")
    p.add_argument("--reuse_contexts", action="store_true", help="Score identical context indices only once per table")
    p.add_argument("--messages", action="store_true", help="Compare cross-region query communication at fixed support")
    p.add_argument("--tiled", action="store_true", help="Use bounded FP32 column tiles for local contexts")
    p.add_argument("--save_scores", action="store_true", help="Archive per-context validation logits for diagnostics")
    p.add_argument("--max_train", type=int, default=32768)
    p.add_argument("--max_test", type=int, default=2048)
    p.add_argument("--datasets", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", help="Both paths use FP32 columns, AMP for other modules")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in (args.name, args.summary or args.name)):
        p.error("Invalid experiment name")
    if args.summary:
        _summarize(args.name, args.summary)
        return
    if args.rare and args.strategies != ["cover"]:
        p.error("--rare requires --strategies cover")
    if args.save_scores and (args.messages or args.rare or args.max_test):
        p.error("Saving expert scores requires unmodified logits and --max_test 0")
    if args.messages and (args.policies != ["soft"] or len(args.strategies) != 1 or args.rare or args.reuse_contexts):
        p.error("Use --messages with one layout, --policies soft and no other expert modifications")
    if args.datasets and not set(args.datasets.split(",")) <= set(LONGDEV):
        p.error("Expected long development tasks")
    if (not 0 <= args.shard < args.shards or min(args.max_train, args.max_test) < 0
            or any(len(set(a)) != len(a) for a in (args.profiles, args.strategies, args.policies, args.sample_seeds))
            or any(not re.fullmatch(r"(2|4|8|16)/([1-9][0-9]|1[0-5][0-9])", s) for s in args.profiles)):
        p.error("Invalid shard, repeated grid key or size")
    args.max_train, args.max_test = args.max_train or None, args.max_test or None
    args.suite, args.max_features, args.min_train = "longdev", 0, 16384
    _evaluate(args)


if __name__ == "__main__":
    main()
