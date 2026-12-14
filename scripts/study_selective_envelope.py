"""Can an output blend alone reproduce the effect of writing into the deep input?

    python scripts/study_selective_envelope.py --name a256_dev --devices 3 --development --execute
    python scripts/study_selective_envelope.py --name a256_dev --summary envelope_256_dev --trace a220_trace

Run on A800. No weights, logits, labels or selected coefficients are stored.
The lower envelope compares one fixed estimator against ALL predeclared blends
per split, separately for each metric. A negative gap to this optimistic
benchmark is not the score of any deployable estimator. No oracle predictions
are returned, reused, or combined. All individual fixed comparisons are saved.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

import torch
import benchmark_selective_scale as scale
import eval_clf as bench
import queue_selective_interventions as queue
import study_selective_anchor as anchor
import study_selective_fair as fair
import study_selective_loo as study
import study_selective_native as native
from study_selective_bound import _bounded



# ---- Logits are captured upstream of all uses of evaluation labels
KEYS = native.INDEX + ["row_key"]
ARMS = {"same": "columnsfix", "bare": "count", "full": "dense"}
FIXED = {"same": "late", "bare": "only", "full": "fullblend"}
MODES = ("logits", "proba")
DEN = 16
OBSERVE = (*ARMS.values(), *FIXED.values(), "shallow", "dual")


def _observe(args: argparse.Namespace, batch: tuple) -> tuple:
    data = study._view(batch, args.seed, True)
    logits = {}

    def intercept(*params: object) -> Iterator[tuple]:
        logits["dense"] = params[-2]
        for tag, prediction, cost in study._methods(*params):
            if tag in OBSERVE:
                logits[tag] = prediction
                yield tag, prediction, cost
            if tag == "dual":
                break

    stream = fair._outputs(args, batch, [17], intercept, study._choose, lambda *_: data)
    return stream, logits, data[-1]


@torch.no_grad()
def _mix(x: torch.Tensor, z: torch.Tensor, mode: str, tick: int) -> torch.Tensor:
    """Endpoints and 1/4 in logits mode must reproduce existing measurements."""
    if mode not in MODES or not 0 <= tick <= DEN or x.ndim != 2 or x.shape != z.shape:
        raise ValueError("Unknown mixture or incompatible classes")
    a = tick / DEN
    if mode == "logits":
        return ((1. - a) * x + a * z).softmax(1)
    return (1. - a) * x.softmax(1) + a * z.softmax(1)


def _grid(logits: dict, order: np.ndarray, labels: np.ndarray, y: np.ndarray, classes: np.ndarray) -> list[dict]:
    if set(logits) != set(OBSERVE):
        raise ValueError("Incomplete capture of reference logits")
    output = []
    for arm, key in ARMS.items():
        for mode in MODES:
            for tick in range(DEN + 1):
                pred = _mix(logits[key], logits["shallow"], mode, tick).cpu().numpy()[:, order]
                scores = bench.metrics(y, labels, pred, classes)
                output.append(dict(arm=arm, mode=mode, tick=tick, auc=scores["auc"], logloss=scores["logloss"]))
    return output


def _run(args: argparse.Namespace) -> None:
    jobs = native._tasks(args)[args.shard]
    root = native.RUNS / args.name
    root.mkdir(exist_ok=True)
    out = root / f"native_{args.shard:02d}.csv"
    meta = native._manifest(args, jobs)
    path = Path(__file__).resolve()
    meta["hashes"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    with out.with_suffix(".json").open("x") as fp:
        json.dump(meta, fp, default=str, indent=2)
    anchor._path(args).touch(exist_ok=False)
    extra = root / f"blends_{args.shard:02d}.csv"
    with scale._resident(True, scale.OFFICIAL), out.open("x", newline="") as fp, extra.open("x", newline="") as bp:
        writer = csv.DictWriter(fp, fieldnames=native.COLS)
        writer.writeheader()
        scans = csv.DictWriter(bp, fieldnames=KEYS + ["arm", "mode", "tick", "auc", "logloss"])
        scans.writeheader()
        for task in jobs:
            suite, name = task["suite"], task["dataset"]
            single = argparse.Namespace(**vars(args), suite=suite)
            for split, xtr, ytr, xte, yte, tr, te in scale._tables(single, task):
                cases, logits, order = _observe(args, (name, split, xtr, ytr, xte))
                identity = dict(suite=suite, dataset=name, split=split, row_key=scale._key(suite, name, split, tr, te))
                classes = np.unique(np.concatenate((ytr, yte)))
                for details, pred, labels in cases:
                    row = identity | details | dict(family=task["family"], strict_source=task["strict_source"])
                    row.update(bench.metrics(yte, labels, pred, classes))
                    row.update(scale._reliability(ytr, yte, labels, pred))
                    writer.writerow({k: row[k] for k in native.COLS})
                for item in _grid(logits, order, labels, yte, classes):
                    scans.writerow(identity | item)
                del logits, cases
                fp.flush()
                bp.flush()
                print(name, split, "done", flush=True)


# ---- Compare fixed estimators, then optimistic diagnostic bounds
def _audit(raw: pd.DataFrame, original: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    keys = KEYS + ["strategy", "active_sha", "n", "q", "k"]
    main = original[(original.strategy == "dense") | ((original.profile == "1/4") & (original.trial == 17))]
    subset = main[main.strategy.str.removeprefix("sample_").isin(OBSERVE)]
    paired = raw.merge(subset, on=keys, how="outer", indicator=True, validate="one_to_one", suffixes=("", "_ref"))
    if not paired._merge.eq("both").all() or len(paired) != len(raw.drop_duplicates(KEYS)) * len(OBSERVE):
        raise ValueError("Inconsistent interventions or ordered supports")
    cols = ["auc", "logloss"]
    rows = paired[keys].copy()
    for key in cols:
        rows[key] = (paired[key] - paired[key + "_ref"]).abs()
    if rows[cols].isna().any().any() or rows[cols].max().max() > 1.e-5:
        raise ValueError("Different scores from the fixed trace")
    width = len(ARMS) * len(MODES) * (DEN + 1)
    if (not curves.groupby(KEYS).size().eq(width).all() or len(curves) != len(raw.drop_duplicates(KEYS)) * width
            or curves.duplicated(KEYS + ["arm", "mode", "tick"]).any()
            or set(curves.arm) != set(ARMS) or set(curves["mode"]) != set(MODES)
            or set(curves.tick) != set(range(DEN + 1)) or not np.isfinite(curves[cols]).all().all()):
        raise ValueError("Incomplete blend grid")
    for arm, key in ARMS.items():
        for tick, tag in ((0, key), (DEN, "shallow"), (DEN // 4, FIXED[arm])):
            ref = raw[raw.strategy.str.removeprefix("sample_") == tag].set_index(KEYS)[cols]
            actual = curves[(curves.arm == arm) & (curves.tick == tick)]
            if tick == DEN // 4:
                actual = actual[actual["mode"] == "logits"]
            check = actual.join(ref.add_suffix("_ref"), on=KEYS, validate="many_to_one")
            if not np.allclose(check[cols], check[["auc_ref", "logloss_ref"]], rtol=0., atol=1.e-10):
                raise ValueError("Endpoint, fixed blend or sample order mismatch")
    return rows


def _gaps(raw: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    base = raw[raw.strategy.eq("sample_dual")]
    keys = KEYS + ["arm"]
    points = curves.copy()
    points["reference"] = points["mode"] + "_" + points.tick.map(lambda v: f"{v:02d}")
    output = [points.drop(columns=["mode", "tick"])]
    for mode, block in (("all", points), *points.groupby("mode")):
        envelope = block.groupby(keys, as_index=False).agg(auc=("auc", "max"), logloss=("logloss", "min"))
        output.append(envelope.assign(reference="bound_" + mode))
    keep = ["family", "strict_source", "n", "q", "k", "auc", "logloss"]
    joined = pd.concat(output, ignore_index=True).merge(base[KEYS + keep], on=KEYS, how="left",
                                                      validate="many_to_one", suffixes=("", "_fixed"))
    if joined.auc_fixed.isna().any():
        raise ValueError("Unmatched fixed predictions")
    joined["d_auc"] = 100. * (joined.auc_fixed - joined.auc)
    joined["d_logloss"] = joined.logloss_fixed - joined.logloss
    joined["band"] = np.where(joined.n >= 16384, "long", "medium")
    return joined


def _summary(raw: pd.DataFrame, curves: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    gaps = _gaps(raw, curves)
    keys = ["suite", "family", "strict_source", "dataset", "band", "arm", "reference"]
    tables = gaps.groupby(keys, as_index=False).mean(numeric_only=True)
    results = []
    for (band, arm, ref), frame in tables.groupby(["band", "arm", "reference"]):
        groups = list(frame.groupby("suite"))
        if len(groups) == 2:
            strict = frame[frame.strict_source].groupby("family", as_index=False).mean(numeric_only=True)
            groups.append(("strict_source", strict))
        for scope, df in groups:
            s = dict(arm=arm, scope=scope, reference=ref, band=band, units=len(df),
                     wins=int((df.d_auc > 0).sum()), ll_wins=int((df.d_logloss < 0).sum()),
                     joint=int(((df.d_auc > 0) & (df.d_logloss < 0)).sum()))
            idx = np.random.default_rng(1789).integers(len(df), size=(20000, len(df)))
            for key in ("d_auc", "d_logloss"):
                lo, hi = np.quantile(df[key].to_numpy()[idx].mean(1), [.025, .975])
                s[key], s[key + "_lo"], s[key + "_hi"] = df[key].mean(), lo, hi
            results.append(s)
    return tables, pd.DataFrame(results)


def _report(args: argparse.Namespace) -> None:
    raw, header = native._read(args.name)
    base, original = native._read(args.trace)
    for path, value in original["hashes"].items():
        if not path.endswith("step-128.ckpt") and header["hashes"].get(path) != value:
            raise ValueError(f"Different experiment source {path}")
    files = sorted((native.RUNS / args.name).glob("blends_*.csv"))
    curves = pd.concat([pd.read_csv(p, dtype={"split": str}) for p in files], ignore_index=True)
    audit = _audit(raw, base, curves)
    tables, summary = _summary(raw, curves)
    dst = native.RUNS / args.summary
    dst.mkdir(exist_ok=False)
    for tag, df in (("summary", summary), ("tables", tables), ("audit", audit), ("observations", raw)):
        df.to_csv(dst / f"{tag}.csv", index=False, mode="x")
    print("Verified", len(audit), "references and", len(curves), "fixed blends")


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
        args.stage = "envelope"
        print(args.stage, len(plan), "processes", args.devices, flush=True)
        if args.execute:
            raise SystemExit(queue._execute(args, plan))


if __name__ == "__main__":
    main()
