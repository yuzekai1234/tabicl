"""Common harness for additional paired interventions after the locked run.

Call via study_selective_label_space.py. One subprocess per table, native
support and queries, shared logits only for accuracy comparisons. Every
deep forward must pass the 12-layer ledger in study_selective_native.py.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

import benchmark_selective_scale as scale
import eval_clf as bench
import queue_selective_interventions as queue
import study_selective_anchor as anchor
import study_selective_fair as fair
import study_selective_loo as study
import study_selective_native as native
import summarize_selective_scale as report
from study_selective_bound import _bounded


# ---- Reuse existing prediction, layer counting and aggregation rules
KEYS = [*native.INDEX, "row_key"]


def _run(args: argparse.Namespace, procedure: Callable, files: list[Path]) -> None:
    jobs = native._tasks(args)[args.shard]
    root = native.RUNS / args.name
    root.mkdir(exist_ok=True)
    out = root / f"native_{args.shard:02d}.csv"
    meta = native._manifest(args, jobs)
    for path in [Path(__file__), *files]:
        meta["hashes"][str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    with out.with_suffix(".json").open("x") as fp:
        json.dump(meta, fp, default=str, indent=2)
    anchor._path(args).touch(exist_ok=False)
    with scale._resident(True, scale.OFFICIAL), out.open("x", newline="") as fp:
        writer = None
        for job in jobs:
            suite, name = job["suite"], job["dataset"]
            cfg = argparse.Namespace(**vars(args), suite=suite)
            for split, xtr, ytr, xte, yte, tr, te in scale._tables(cfg, job):
                batch = (name, split, xtr, ytr, xte)
                audit = {}

                def methods(*params: object):
                    for tag, logits, cost, extra in procedure(*params):
                        audit.update(extra)
                        yield tag, logits, cost

                stream = fair._outputs(args, batch, args.sample_seeds, methods, study._choose, study._view)
                key = scale._key(suite, name, split, tr, te)
                classes = np.unique(np.concatenate((ytr, yte)))
                for info, proba, labels in stream:
                    if (not np.isfinite(proba).all() or (proba < 0).any()
                            or not np.allclose(proba.sum(1), 1., atol=2.e-5)):
                        raise ValueError("Invalid probability table")
                    values = dict(suite=suite, family=job["family"], strict_source=job["strict_source"],
                                  row_key=key, **info)
                    values.update(bench.metrics(yte, labels, proba, classes))
                    values.update(scale._reliability(ytr, yte, labels, proba))
                    if writer is None:
                        writer = csv.DictWriter(fp, fieldnames=native.COLS + ["diagnostics"])
                        writer.writeheader()
                    record = {k: values[k] for k in native.COLS}
                    writer.writerow(record | dict(diagnostics=json.dumps(audit, allow_nan=False, sort_keys=True)))
                    audit.clear()
                    fp.flush()


def _audit(raw: pd.DataFrame, source: pd.DataFrame, rules: tuple, shared: tuple, cfg: dict) -> pd.DataFrame:
    fields = KEYS + ["strategy", "active_sha", "n", "q", "k", "profile", "trial"]
    dense = raw.strategy.eq("dense")
    paired = raw[~dense]
    group = KEYS + ["profile", "trial"]
    tags = paired.strategy.str.removeprefix("sample_")
    if (set(tags) != set(rules) or paired.duplicated(group + ["strategy"]).any()
            or paired.groupby(group).active_sha.nunique().ne(1).any() or not np.isfinite(raw[report.QUALITY]).all().all()
            or set(paired.profile) != set(cfg["profiles"]) or set(paired.trial) != set(cfg["sample_seeds"])
            or len(paired) != dense.sum() * len(cfg["profiles"]) * len(cfg["sample_seeds"]) * len(rules)):
        raise ValueError("Missing arms, mismatched K supports or incomplete assignments")
    main = source[source.strategy.eq("dense") | (
        source.profile.isin(cfg["profiles"]) & source.trial.isin(cfg["sample_seeds"])
        & source.strategy.str.removeprefix("sample_").isin(shared)
    )]
    obs = raw[dense | raw.strategy.str.removeprefix("sample_").isin(shared)]
    match = obs.merge(main, on=fields, how="outer", validate="one_to_one", indicator=True, suffixes=("", "_ref"))
    if not match._merge.eq("both").all() or len(match) != len(obs) or not set(shared).issubset(set(rules)):
        raise ValueError("Mismatched reference transactions")
    output = match[fields].copy()
    for key in ("auc", "logloss"):
        output[key] = (match[key] - match[key + "_ref"]).abs()
        if output[key].isna().any() or output[key].max() > 1.e-5:
            raise ValueError("Reference computation changed")
    return output


def _compare(raw: pd.DataFrame, refs: tuple) -> pd.DataFrame:
    test = raw[raw.strategy.ne("dense")].copy()
    test["point"] = test.strategy.str.removeprefix("sample_")
    test["sample_seed"] = test.trial
    metrics = [*report.QUALITY, "tail_logloss"]
    output = []
    for ref in ("dense", *refs):
        base = raw[raw.strategy.eq("dense")] if ref == "dense" else test[test.point.eq(ref)]
        ids = KEYS if ref == "dense" else KEYS + ["profile", "trial", "active_sha"]
        matched = test[~test.point.eq(ref)].join(
            base.set_index(ids)[metrics].add_prefix("ref_"), on=ids, validate="many_to_one",
        )
        if matched.ref_auc.isna().any():
            raise ValueError("Missing comparison partner")
        for key in metrics:
            matched["d_" + key] = (matched[key] - matched["ref_" + key]) * (100 if key in ("auc", "acc") else 1)
        output.append(matched.assign(reference=ref, precision="amp"))
    joined = pd.concat(output, ignore_index=True)
    return joined.assign(slots=joined.fraction, single_states=joined.state_ratio, single_pairs=joined.total_pairs)


def _report(args: argparse.Namespace, rules: tuple, shared: tuple, refs: tuple) -> None:
    raw, header = native._read(args.name)
    base, original = native._read(args.trace)
    for path, value in original["hashes"].items():
        if not path.endswith("step-128.ckpt") and header["hashes"].get(path) != value:
            raise ValueError(f"Different experiment source {path}")
    audit = _audit(raw, base, rules, shared, header["args"])
    pairs = _compare(raw, refs)
    tables, summaries = [], []
    for (profile, long), block in pairs.groupby(["profile", pairs.n >= 16384]):
        tag = dict(profile=profile, band="long" if long else "medium")
        rows = report._tables(block)
        tables.append(rows.assign(**tag))
        summaries.append(report._summarize(rows, 20000).assign(**tag))
    details = pd.json_normalize(raw.pop("diagnostics").map(json.loads))
    records = pd.concat([raw.reset_index(drop=True), details], axis=1)
    dst = native.RUNS / args.summary
    dst.mkdir(exist_ok=False)
    for name, data in (("tables", pd.concat(tables)), ("summary", pd.concat(summaries)),
                       ("audit", audit), ("observations", records)):
        data.to_csv(dst / f"{name}.csv", index=False, mode="x")
    print("Verified", len(raw), "records with", len(audit), "matching reference measurements")


# ---- One launch per experiment, one subprocess per table
def launch(
    path: str,
    procedure: Callable,
    rules: tuple,
    shared: tuple,
    refs: tuple = ("late", "dual"),
    files: tuple = (),
) -> None:
    """Execute or summarize a fixed set of interventions on identical ordered IDs."""
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--devices", type=int, choices=range(8), nargs="+")
    p.add_argument("--development", action="store_true")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--suites", nargs="+", choices=("longdev", "tabarena", "talent"))
    p.add_argument("--shards", type=int)
    p.add_argument("--shard", type=int)
    p.add_argument("--summary")
    p.add_argument("--trace")
    p.add_argument("--sample_seeds", type=int, nargs="+", default=[17])
    p.add_argument("--profiles", nargs="+", choices=("1/4", "1/2", "1/8"), default=["1/4"])
    p.set_defaults(
        seed=42, sample_seed=17, catalog="a53_catalog", min_train=8193, max_native=0, target=8192,
        datasets=None, ckpt=scale.OFFICIAL, tabarena_repeats=1, train_cap=0, query_cap=0, stage="cost",
        limit=4096, encoder="first", selectors=["sample"], original_delta=False, reader="paired", memory="wide",
    )
    args = p.parse_args()
    names = (args.name, args.summary, args.trace)
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", n) for n in names if n is not None)
            or sum(n is not None for n in names[1:]) not in (0, 2)
            or not set(args.sample_seeds) <= {17, 71, 209, 312, 873}
            or any(len(v) != len(set(v)) for v in [args.profiles, args.sample_seeds])):
        p.error("Invalid experiment")
    if args.summary:
        _report(args, rules, shared, refs)
    elif args.shard is not None:
        if not args.suites or not args.shards or not 0 <= args.shard < args.shards:
            p.error("Invalid task assignment")
        with _bounded():
            _run(args, procedure, [Path(path), *map(Path, files)])
    else:
        if (not args.devices or len(set(args.devices)) != len(args.devices)
                or (native.LOGS / args.name).exists() or (scale.RESULTS / args.name).exists()):
            p.error("Use a fresh name and distinct devices")
        plan = queue._plan(args)
        for _, _, _, command, _, _ in plan:
            if Path(command[2]).name != "profile_selective_transfer.py":
                raise ValueError("Unrecognized launcher plan")
            command[2] = str(Path(path).resolve())
            command.extend(["--sample_seeds", *map(str, args.sample_seeds), "--profiles", *args.profiles])
        args.stage = Path(path).stem
        print(args.stage, len(plan), "processes", args.devices, flush=True)
        if args.execute:
            raise SystemExit(queue._execute(args, plan))
