"""Quantify the role of exact input overlap on the frozen transfer grid.

    python scripts/study_selective_overlap_pairs.py --name a251_dev --devices 3 --development --execute
    python scripts/study_selective_overlap_pairs.py --name a251_dev --summary overlap_251_dev --trace a220_trace

On A800. For the original independent suites omit --development. Recompute
predictions with support-selection seed 17 and require agreement with the
audited trace. No change to the assignment, model or scoring population.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

import _selective_overlap_pairs as pairs
import benchmark_selective_scale as scale
import eval_clf as bench
import queue_selective_interventions as queue
import study_selective_anchor as anchor
import study_selective_fair as fair
import study_selective_loo as study
import study_selective_native as native
from study_selective_bound import _bounded


# ---- Exact row overlap, calculated without test labels
KEYS = native.INDEX + ["row_key"]
CONTRASTS = ("dense", "late", "subset", "baredual", "fullblend", "shallow", "mismatchdual", "wrongdual")


def _infer(args: argparse.Namespace, batch: tuple) -> tuple:
    data = study._view(batch, args.seed, True)
    clf, x, y, _ = data
    n = len(y)
    seed = bench._seed(batch[0], batch[1], 17)
    ids, _ = study._choose(x[:n], y, clf.n_classes_, (n + 3) // 4, seed, args.limit, "sample")
    zones = pairs._zones(x[:n], ids, x[n:], seed)
    stream = fair._outputs(args, batch, [17], study._methods, study._choose, lambda *_: data)
    return zones, anchor._signature(ids), stream


def _run(args: argparse.Namespace) -> None:
    jobs = native._tasks(args)[args.shard]
    root = native.RUNS / args.name
    root.mkdir(exist_ok=True)
    out = root / f"native_{args.shard:02d}.csv"
    meta = native._manifest(args, jobs)
    for file in (__file__, pairs.__file__):
        path = Path(file).resolve()
        meta["hashes"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    with out.with_suffix(".json").open("x") as fp:
        json.dump(meta, fp, default=str, indent=2)
    anchor._path(args).touch(exist_ok=False)
    with scale._resident(True, scale.OFFICIAL), out.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=native.COLS + ["assigned"] + pairs.COLS)
        writer.writeheader()
        for task in jobs:
            suite, name = task["suite"], task["dataset"]
            single = argparse.Namespace(**vars(args), suite=suite)
            for split, xtr, ytr, xte, yte, tr, te in scale._tables(single, task):
                zones, assigned, cases = _infer(args, (name, split, xtr, ytr, xte))
                key = scale._key(suite, name, split, tr, te)
                classes = np.unique(np.concatenate((ytr, yte)))
                for details, pred, labels in cases:
                    if (not np.isfinite(pred).all() or (pred < 0).any()
                            or not np.allclose(pred.sum(1), 1., atol=2.e-5)):
                        raise ValueError("Invalid probabilities")
                    row = dict(suite=suite, family=task["family"], strict_source=task["strict_source"],
                               row_key=key, **details)
                    row.update(bench.metrics(yte, labels, pred, classes))
                    row.update(scale._reliability(ytr, yte, labels, pred))
                    parts = pairs._breakdown(yte, labels, pred, classes, zones)
                    writer.writerow({k: row[k] for k in native.COLS} | {"assigned": assigned} | parts)
                    fp.flush()
                print(name, split, "done", flush=True)


# ---- Ensure the original metrics and all their individual contributions agree
def _audit(raw: pd.DataFrame, original: pd.DataFrame) -> pd.DataFrame:
    keys = KEYS + ["strategy", "active_sha", "n", "q", "k"]
    main = original[(original.strategy == "dense") | ((original.profile == "1/4") & (original.trial == 17))]
    # The reference additionally benchmarks the all-row encoder and
    # differential reader. Neither is part of this overlap experiment.
    extras = {"sample_" + tag for tag in native.ORIGINAL}
    main = main[~main.strategy.isin(extras)]
    match = raw.merge(main, on=keys, how="outer", indicator=True, validate="one_to_one", suffixes=("", "_ref"))
    if (not match._merge.eq("both").all() or not raw.groupby(KEYS).assigned.nunique().eq(1).all()
            or not (raw.assigned.eq(raw.active_sha) | raw.strategy.eq("dense")).all()):
        raise ValueError("Wrong active assignments")
    for key, expected in (("fraction", 1.), ("mass", 1.), ("auc", raw.auc), ("ll", raw.logloss)):
        cols = [name + "_" + key for name in pairs.STRATA]
        if not np.isfinite(raw[cols]).all().all() or not np.allclose(
            raw[cols].sum(1), expected, rtol=0., atol=1.e-10
        ):
            raise ValueError(f"Incomplete decomposition for {key}")
        if key in ("fraction", "mass") and raw.groupby(KEYS)[cols].nunique().ne(1).any().any():
            raise ValueError("Model-dependent denominator")
    audit = match[keys].copy()
    for key in ("auc", "logloss"):
        gap = (match[key] - match[key + "_ref"]).abs()
        if not np.isfinite(gap).all() or gap.max() > 1.e-5:
            raise ValueError("Reference metric differs")
        audit["gap_" + key] = gap
    return audit


def _complete(raw: pd.DataFrame) -> None:
    expected = {"dense", *("sample_" + tag for tag in study.MODES)}
    if (set(raw.strategy) != expected or raw.duplicated([*KEYS, "strategy"]).any()
            or raw.groupby(KEYS).size().ne(len(expected)).any()):
        raise ValueError("Missing or additional overlap arms")


def _summarize(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    main = raw[raw.strategy == "sample_dual"]
    pieces = []
    for tag in CONTRASTS:
        other = raw[raw.strategy == ("dense" if tag == "dense" else "sample_" + tag)]
        if len(main) != len(other) or not len(main):
            raise ValueError(f"Incomplete control {tag}")
        merged = main.join(other.set_index(KEYS)[["auc", "logloss", *pairs.COLS]].add_prefix("baseline_"),
                           on=KEYS, validate="one_to_one")
        columns = [*native.INDEX, "family", "strict_source", "n", "q", "k"]
        output = merged[columns].copy().assign(reference=tag, band=np.where(merged.n >= 16384, "long", "medium"))
        output["d_auc"] = 100 * (merged.auc - merged.baseline_auc)
        output["d_logloss"] = merged.logloss - merged.baseline_logloss
        for name in pairs.STRATA:
            for key in ("fraction", "mass"):
                output[name + "_" + key] = merged[name + "_" + key]
            for field, factor in (("auc", 100), ("ll", 1)):
                key = name + "_" + field
                output["d_" + key] = factor * (merged[key] - merged["baseline_" + key])
        pieces.append(output)
    keys = ["suite", "family", "strict_source", "dataset", "band", "reference"]
    tables = pd.concat(pieces, ignore_index=True).groupby(keys, as_index=False).mean(numeric_only=True)
    results = []
    for (band, ref), frame in tables.groupby(["band", "reference"]):
        groups = list(frame.groupby("suite"))
        if len(groups) == 2:
            strict = frame[frame.strict_source].groupby("family", as_index=False).mean(numeric_only=True)
            groups.append(("strict_source", strict))
        for scope, g in groups:
            s = g.mean(numeric_only=True).to_dict()
            s.update(scope=scope, reference=ref, band=band, units=len(g))
            idx = np.random.default_rng(1789).integers(len(g), size=(20000, len(g)))
            for key in [col for col in g if col.startswith("d_")]:
                lo, hi = np.quantile(g[key].to_numpy()[idx].mean(1), [.025, .975])
                s[key + "_lo"], s[key + "_hi"] = lo, hi
            results.append(s)
    return tables, pd.DataFrame(results)


def _report(args: argparse.Namespace) -> None:
    raw, header = native._read(args.name)
    base, original = native._read(args.trace)
    for path, value in original["hashes"].items():
        if not path.endswith("step-128.ckpt") and header["hashes"].get(path) != value:
            raise ValueError(f"Different experiment source {path}")
    _complete(raw)
    audit = _audit(raw, base)
    tables, summary = _summarize(raw)
    dst = native.RUNS / args.summary
    dst.mkdir(exist_ok=False)
    for tag, df in (("summary", summary), ("tables", tables), ("audit", audit), ("observations", raw)):
        df.to_csv(dst / f"{tag}.csv", index=False, mode="x")
    print("Verified", len(audit), "overlap records. Maximum gaps", audit[["gap_auc", "gap_logloss"]].max().to_dict())


def main() -> None:
    """Keep the fixed suite and a separate process per table for all arms."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--devices", type=int, choices=range(8), nargs="+")
    p.add_argument("--development", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--suites", nargs="+", choices=("longdev", "tabarena", "talent"))
    p.add_argument("--shards", type=int)
    p.add_argument("--shard", type=int)
    p.add_argument("--summary")
    p.add_argument("--trace")
    p.set_defaults(
        seed=42, sample_seed=17, catalog="a53_catalog", min_train=8193, max_native=0, target=8192,
        datasets=None, ckpt=scale.OFFICIAL, tabarena_repeats=1, train_cap=0, query_cap=0, stage="cost",
        sample_seeds=[17], profiles=["1/4"], limit=4096, encoder="first", selectors=["sample"],
        original_delta=False, reader="paired", memory="wide",
    )
    args = p.parse_args()
    names = (args.name, args.summary, args.trace)
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", n) for n in names if n is not None)
            or sum(n is not None for n in names[1:]) not in (0, 2)):
        p.error("Invalid experiment")
    if args.summary:
        _report(args)
    elif args.shard is not None:
        if not args.suites or not args.shards or not 0 <= args.shard < args.shards:
            p.error("Invalid task assignment")
        with _bounded():
            _run(args)
    else:
        if (not args.devices or len(set(args.devices)) != len(args.devices)
                or (native.LOGS / args.name).exists() or (scale.RESULTS / args.name).exists()):
            p.error("Use a fresh name and distinct devices")
        plan = queue._plan(args)
        for _, _, _, command, _, _ in plan:
            if Path(command[2]).name != "profile_selective_transfer.py":
                raise ValueError("Unrecognized launcher plan")
            command[2] = str(Path(__file__).resolve())
        args.stage = "overlap"
        print(args.stage, len(plan), "processes", args.devices, flush=True)
        if args.execute:
            raise SystemExit(queue._execute(args, plan))


if __name__ == "__main__":
    main()
