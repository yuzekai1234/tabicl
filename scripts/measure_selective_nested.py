"""Time the enhanced full baseline and restore omitted keys at fixed input.

    python scripts/measure_selective_nested.py --name a249_dev --devices 3 --development --execute
    python scripts/measure_selective_nested.py --name a249_dev --summary nested_249_dev \
        --trace a220_trace --teacher a239_dev

For the transfer grid use --devices 4 5 --execute without --development.
Each task runs in its own process. Do not add neural inferences to fit().
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import random
import re
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
import torch

import _selective_dense_reader as enhanced
import _selective_fixed_teacher as fixed
import _selective_nested as experiment
import benchmark_selective_scale as scale
import eval_clf as bench
import queue_selective_interventions as queue
import report_selective_mechanisms as matches
import study_selective_anchor as anchor
import study_selective_dense_reader as reader
import study_selective_native as native
from _selective_nested import POINTS, _budget, _predict
from benchmark_selective_real import _now
from study_selective_bound import _bounded
from tabicl.selective import AnchorClassifier


# ---- One shallow bank, with five banks only for the fully enhanced teacher
KEYS = [*native.INDEX, "row_key"]
COMPARISONS = (
    ("dual", "dense"), ("dual", "fullblend"), ("dual", "fullwrite"), ("dual", "overlay"),
    ("dual", "baredual"), ("baredual", "carry"), ("carry", "overlay"), ("unshifted", "overlay"),
    ("overlay", "fullblend"), ("fullwrite", "fullblend"), ("fullwrite", "overlay"),
)


@torch.no_grad()
def _measure(
    x, y, query, truth, point: str, seed: int, warmup: bool,
) -> dict:
    n, q = len(y), len(query)
    work = _budget(point, n, q)
    evidence = {"input_sha": ""}
    gc.collect()
    start = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = _now()
        student = AnchorClassifier.from_budget(anchor.OFFICIAL, work["selected"], sample_seed=seed, device="cuda:0")
        student.fit(x, y)
        t1 = _now()
        if warmup:
            ledger = anchor.DeepLedger(student.engine_.model_.icl_predictor)
            (prob, raw), cost = ledger.measure(lambda: _predict(student, point, query, evidence, True))
            verified = anchor._verify(dict(strategy=point, probes=0, **cost), n, q, work["deep"])
            if verified["updates"] != work["support_updates"] or verified["query_updates"] != work["query_updates"]:
                raise ValueError("Unaccounted support updates")
        else:
            prob, raw = _predict(student, point, query, evidence, False)
        t2 = _now()
    peak = (torch.cuda.max_memory_allocated() - start) / 2**20
    if (len(student.ids_) != work["selected"] or len(student.probes_) or student.n_contexts_ != 1
            or not np.isfinite(prob).all() or not np.allclose(prob.sum(1), 1, atol=2e-5)):
        raise ValueError("Inconsistent selection or scores")
    classes = np.unique(np.concatenate((y, truth)))

    def score(values) -> dict:
        metrics = bench.metrics(truth, student.classes_, values, classes)
        return dict(auc=metrics["auc"], logloss=metrics["logloss"])

    control = score(raw) if raw is not None else {"auc": np.nan, "logloss": np.nan}
    return dict(
        point=point, n=n, q=q, **work, **evidence, **score(prob), active_sha=anchor._signature(student.ids_),
        unshifted_auc=control["auc"], unshifted_logloss=control["logloss"],
        fit_ms=1000 * (t1 - t0), predict_ms=1000 * (t2 - t1), cold_ms=1000 * (t2 - t0), peak_mib=peak,
    )


def _run(args: argparse.Namespace) -> None:
    jobs = native._tasks(args)[args.shard]
    root = scale.RESULTS / args.name
    root.mkdir(exist_ok=True)
    path = root / f"timing_{args.shard:02d}.csv"
    meta = scale._fingerprint(args, jobs)
    for file in (
        __file__, native.__file__, anchor.__file__, enhanced.__file__, fixed.__file__, experiment.__file__,
    ):
        p = Path(file).resolve()
        meta["hashes"][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    meta["tables"] = [(job["suite"], job["dataset"]) for job in jobs]
    with path.with_suffix(".json").open("x") as fp:
        json.dump(meta, fp, indent=2, default=str)
    with path.open("x", newline="") as fp:
        writer = None
        for job in jobs:
            suite, name = job["suite"], job["dataset"]
            cfg = argparse.Namespace(**vars(args), suite=suite)
            for split, x, y, query, truth, tr, te in scale._tables(cfg, job):
                key = scale._key(suite, name, split, tr, te)
                rng = random.Random(bench._seed(name, split, "nested"))
                for rep in range(-1, 3):
                    for point in rng.sample(POINTS, len(POINTS)):
                        result = _measure(x, y, query, truth, point, bench._seed(name, split, 17), rep == -1)
                        row = dict(suite=suite, dataset=name, family=job["family"], strict_source=job["strict_source"],
                                   split=split, row_key=key, rep=rep, **result)
                        if writer is None:
                            writer = csv.DictWriter(fp, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        fp.flush()
                    print(suite, name, split, rep, flush=True)


# ---- Pair warmup hashes, selection order, accuracy and schedule
def _audit(raw: pd.DataFrame) -> pd.DataFrame:
    keys = KEYS + ["point"]
    if (raw.duplicated(keys + ["rep"]).any() or set(raw.point) != set(POINTS)
            or set(raw.rep) != {-1, 0, 1, 2} or not raw.groupby(KEYS).size().eq(4 * len(POINTS)).all()
            or not np.isfinite(raw[["cold_ms", "fit_ms", "predict_ms", "peak_mib", "auc", "logloss"]]).all().all()
            or not raw.cold_ms.gt(0).all() or raw.groupby(keys).active_sha.nunique().ne(1).any()
            or raw[raw.point != "dense"].groupby(KEYS).active_sha.nunique().ne(1).any()
            or raw.groupby(KEYS)[["family", "strict_source", "n", "q"]].nunique().ne(1).any().any()):
        raise ValueError("Incomplete nested timing or changed keys")
    if raw.groupby(keys)[["auc", "logloss"]].nunique().ne(1).any().any():
        raise ValueError("Scores changed across repetitions")
    for row in raw.itertuples():
        if any(value != getattr(row, field) for field, value in _budget(row.point, row.n, row.q).items()):
            raise ValueError("Wrong charged slots")
    warm = raw[(raw.rep == -1) & raw.point.isin(("carry", "overlay"))]
    if (warm.input_sha.isna().any() or not warm.input_sha.str.len().eq(64).all()
            or warm.groupby(KEYS).input_sha.nunique().ne(1).any()):
        raise ValueError("Different K states or write scores before neural attention")
    groups = keys + ["family", "strict_source", "active_sha"]
    med = raw[raw.rep >= 0].groupby(groups, as_index=False).median(numeric_only=True)
    carry = med[med.point == "carry"].copy().set_index(KEYS)
    extra = warm[warm.point == "carry"].set_index(KEYS).loc[carry.index]
    for value in ("auc", "logloss"):
        carry[value] = extra["unshifted_" + value]
    if not np.isfinite(carry[["auc", "logloss"]]).all().all():
        raise ValueError("Missing pre-correction prediction")
    carry["point"] = "unshifted"
    # Same forward for both decodings. The alternate output has no separate latency.
    carry[["cold_ms", "fit_ms", "predict_ms", "peak_mib"]] = np.nan
    return pd.concat([med, carry.reset_index()], ignore_index=True).drop(
        columns=["unshifted_auc", "unshifted_logloss", "rep"]
    )


def _common(med: pd.DataFrame, trace: str, teacher: str, hashes: dict) -> pd.DataFrame:
    with patch.dict(matches.REQUIRED, native=("dual", "baredual", "fullblend"), teacher=("dual", "fullwrite")):
        short, main = matches._load("native", trace)
        with patch.object(native, "_traces", reader._traces):
            long, full = matches._load("teacher", teacher)
    for manifest in (main, full):
        for path, value in manifest["hashes"].items():
            if path in hashes and hashes[path] != value:
                raise ValueError(f"Changed experiment code: {path}")
    gaps = []
    for point, other in (
        ("dense", short["native.dense"]), ("dual", short["native.dual"]),
        ("fullblend", short["native.fullblend"]), ("baredual", short["native.baredual"]),
        ("fullwrite", long["teacher.fullwrite"]),
    ):
        keys = KEYS + ["n", "q"] + ([] if point == "dense" else ["active_sha"])
        ref = other[other.sample_seed == 17]
        part = med[med.point == point]
        merged = part.merge(ref, on=keys, validate="one_to_one", how="outer", indicator=True, suffixes=("", "_ref"))
        if not merged._merge.eq("both").all():
            raise ValueError("Unmatched set of support rows")
        record = merged[KEYS].copy().assign(point=point)
        for metric in ("auc", "logloss"):
            record["gap_" + metric] = (merged[metric] - merged[metric + "_ref"]).abs()
        gaps.append(record)
    return pd.concat(gaps, ignore_index=True)


def _summarize(med: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = []
    for point, reference in COMPARISONS:
        data = med[med.point == point].copy()
        keep = ["auc", "logloss", "cold_ms", "peak_mib"]
        ref = med[med.point == reference].set_index(KEYS)[keep]
        pair = data.join(ref.add_prefix("ref_"), on=KEYS, validate="one_to_one")
        pairs.append(pair.assign(
            reference=reference, d_auc=100 * (pair.auc - pair.ref_auc), d_logloss=pair.logloss - pair.ref_logloss,
            log_speed=np.log(pair.ref_cold_ms / pair.cold_ms),
            band=np.where(pair.n >= 16384, "long", "medium"),
        ))
    keys = ["suite", "dataset", "family", "strict_source", "point", "reference", "band"]
    tables = pd.concat(pairs, ignore_index=True).groupby(keys, as_index=False).mean(numeric_only=True)
    output_rows = []
    for (band, point, ref), frame in tables.groupby(["band", "point", "reference"]):
        groups = list(frame.groupby("suite"))
        if len(groups) == 2:
            strict = frame[frame.strict_source].groupby("family", as_index=False).mean(numeric_only=True)
            strict["dataset"] = strict.family
            groups.append(("strict_source", strict))
        for scope, group in groups:
            results = group.mean(numeric_only=True).to_dict()
            worst = group.loc[group.d_auc.idxmin()]
            results.update(
                scope=scope, point=point, reference=ref, band=band, units=len(group),
                wins=int((group.d_auc > 0).sum()), worst=worst.d_auc, worst_name=worst.dataset,
                speed=np.exp(results["log_speed"]),
            )
            idx = np.random.default_rng(1789).integers(len(group), size=(20000, len(group)))
            for key in ("d_auc", "d_logloss", "log_speed"):
                if group[key].isna().all():
                    continue
                vals = np.quantile(group[key].to_numpy()[idx].mean(1), [.025, .975])
                if key == "log_speed":
                    vals, key = np.exp(vals), "speed"
                results[key + "_lo"], results[key + "_hi"] = vals
            output_rows.append(results)
    return tables, pd.DataFrame(output_rows)


def _report(args: argparse.Namespace) -> None:
    if (native.LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Incomplete workers")
    paths = sorted((scale.RESULTS / args.name).glob("timing_*.csv"))
    headers = [json.loads(p.with_suffix(".json").read_text()) for p in paths]
    spec = headers[0]["args"]
    if (len(paths) != spec["shards"] or any(
        m["hashes"] != headers[0]["hashes"] or m["args"] != dict(spec, shard=i)
        for i, m in enumerate(headers)
    )):
        raise ValueError("Inconsistent timing setup")
    shards = []
    for path, header in zip(paths, headers):
        data = pd.read_csv(path, dtype={"split": str})
        # Original one-table shards stored the task only in the adjoining
        # manifest. No guessing by order, file name or benchmark score.
        if "dataset" not in data:
            if len(header["tables"]) != 1 or not data.suite.eq(header["tables"][0][0]).all():
                raise ValueError("Ambiguous table identity")
            data["dataset"] = header["tables"][0][1]
        if set(zip(data.suite, data.dataset)) != set(map(tuple, header["tables"])):
            raise ValueError("Worker table identity mismatch")
        shards.append(data)
    raw = pd.concat(shards, ignore_index=True)
    med = _audit(raw)
    gaps = _common(med, args.trace, args.teacher, headers[0]["hashes"])
    tables, summary = _summarize(med)
    dst = scale.RESULTS / args.summary
    dst.mkdir(exist_ok=False)
    for label, frame in (("tables", tables), ("summary", summary), ("observations", raw), ("audit", gaps)):
        frame.to_csv(dst / f"{label}.csv", index=False, mode="x")
    print("Verified", len(raw), "intervals incl. warmups, max gaps", gaps[["gap_auc", "gap_logloss"]].max().to_dict())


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
    p.add_argument("--teacher")
    p.set_defaults(
        seed=42, sample_seed=17, catalog="a53_catalog", min_train=8193, max_native=0, target=8192,
        datasets=None, ckpt=scale.OFFICIAL, tabarena_repeats=1, train_cap=0, query_cap=0, stage="cost",
    )
    args = p.parse_args()
    names = (args.name, args.summary, args.trace, args.teacher)
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", n) for n in names if n is not None)
            or sum(n is not None for n in names[1:]) not in (0, 3)):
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
        args.stage = "nested"
        print(args.stage, len(plan), "processes", args.devices, flush=True)
        if args.execute:
            raise SystemExit(queue._execute(args, plan))


if __name__ == "__main__":
    main()
