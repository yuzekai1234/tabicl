"""Validate the native length experiment and report paired differences by table.

Run on the A800 deployment:
    python scripts/summarize_selective_scale.py --runs a60_dev --out scale_60 \
        --references dense/1/0 dense/4/0

A repeat estimates measurement noise. A seed or a fold is paired within one
table. Only tables or provenance families are resampled for confidence bounds.
The input grid must contain complete results for every selected configuration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


# ---- Input validation
ROOT = Path("/data/yzk/tabicl")
RESULTS = ROOT / "results/selective"
LOGS = ROOT / "logs/selective"
KEYS = ["suite", "dataset", "split", "row_key", "precision", "sample_seed", "seed"]
SHAPE = ["n", "d", "q", "classes", "family", "strict_source", "tail_count"]
CONFIG = ["point", "method", "views", "actual_views", "k", "contexts", "support_slots", "probes"]
QUALITY = ["auc", "logloss", "acc", "brier", "ece"]
TIMES = ["fit_ms", "predict_ms", "cold_ms", "repeat_ms", "peak_mib", "cache_mib", "repeat_diff"]
DIRECT = {
    "codespaired", "codespairedbase", "codespairedshift", "codespairedplain", "codespairedfused",
    "paired", "pairedbase", "pairedshift", "pairedplain", "pairedfused",
    "codesfold", "codesfoldbase", "codesfoldshift", "codesfoldplain", "codesfoldfused",
    "fold", "foldbase", "foldshift", "foldplain", "foldfused",
    "hold", "direct", "codesproject", "codesprojectfloor", "codesprojectlocal", "codesprojectonly",
    "codesprojectbase",
    "codescross", "codescrossshift", "codescrossblend", "codescrossbase",
    "codescrossfree", "codescrossmix", "codesmix", "codescrosslocal",
    "codescrossbare", "codescrossboth", "codesloo", "codeslooshift", "codeslooblend",
    "codeslooboth", "codesloobase", "codesloolocal", "codesloolow",
    "codesloofused", "codesloofusedshift", "codesloofusedbase", "codescut", "codescount",
    "looboth", "looshift", "loobase", "loofused", "cut", "count",
}


def _read(run: str) -> tuple[pd.DataFrame, dict]:
    if (LOGS / run / "exit_code").read_text().strip() != "0":
        raise ValueError(f"Incomplete run: {run}")
    root = RESULTS / run
    items, headers, jobs = [], [], []
    for i, path in enumerate(sorted(root.glob("scale_*.csv"))):
        data = pd.read_csv(path, dtype={"split": str})
        cfg = json.loads(path.with_suffix(".json").read_text())
        args = cfg["args"]
        if (args["shard"] != i or args["name"] != run
                or set(data.dataset) != set(cfg["jobs"]) or set(data.suite) - {args["suite"]}):
            raise ValueError(f"Incomplete or mislabeled shard: {path}")
        jobs.extend(cfg["jobs"])
        headers.append(dict(hashes=cfg["hashes"], args={k: v for k, v in args.items() if k != "shard"}))
        items.append(data)
    if (not items or len(items) != headers[0]["args"]["shards"] or not all(h == headers[0] for h in headers)
            or len(set(jobs)) != len(jobs)):
        raise ValueError("Missing shards, duplicate assignments or inconsistent experiment identity")
    args = headers[0]["args"]
    catalog = pd.read_csv(RESULTS / args["catalog"] / "tables.csv")
    rows = catalog[(catalog.suite == args["suite"]) & catalog.native_classes
                   & catalog.support.between(args["min_train"], args["max_native"] or np.inf)]
    if args["datasets"]:
        rows = rows[rows.dataset.isin(args["datasets"])]
    reps = args["tabarena_repeats"] if args["suite"] == "tabarena" else 1
    raw = pd.concat([v for v in items if not v.empty], ignore_index=True)
    for task in rows.itertuples():
        part = raw[raw.dataset == task.dataset]
        if (part.split.nunique() != task.splits * reps or set(part.family) != {task.family}
                or set(part.strict_source) != {task.strict_source}
                or set(part.n) - set(range(min(task.support, args["train_cap"] or task.support),
                                            min(task.support_max, args["train_cap"] or task.support_max) + 1))):
            raise ValueError(f"Catalog mismatch for {task.dataset}")
    if set(jobs) != set(rows.dataset):
        raise ValueError("Missing tables or unexpected assignment")
    return _validate(raw, args), headers[0]


def _validate(raw: pd.DataFrame, args: dict) -> pd.DataFrame:
    """Check the declared cross product and collapse only timing repetitions."""
    timed = args["timed"]
    if "preloaded" in args and ("preloaded" not in raw or not (raw.preloaded == args["preloaded"]).all()):
        raise ValueError("Inconsistent resident model policy")
    anchors = raw.method.str.startswith(("a1_", "am_", "ash_", "acy_"))
    if "probes" not in raw and not anchors.any():
        raw = raw.assign(probes=0)
    if "probes" not in raw or not (raw.loc[~anchors, "probes"] == 0).all():
        raise ValueError("Missing calibration cost or unexpected probe rows")
    for row in raw[anchors].itertuples():
        prefix, _, readout, limit, _ = row.method.split("_")
        name = readout.removesuffix("idx")
        count = 0 if name in DIRECT or name.endswith("raw") else min(int(limit), max(1, (row.n - row.k) // 3))
        views = 1 if prefix == "a1" else row.actual_views
        cap = row.k if prefix in ("a1", "ash") else min(row.n, views * row.k)
        if (row.probes != count * views or row.contexts != views or not row.k <= row.unique_support <= cap):
            raise ValueError("Invalid probe or support count across contexts")
    metrics = QUALITY + (TIMES if timed else [])
    if (raw.empty or raw.error.fillna("").ne("").any()
            or raw[KEYS + SHAPE + CONFIG].isna().any().any()
            or not np.isfinite(raw[metrics]).all().all()
            or not np.isfinite(raw.loc[raw.tail_count > 0, "tail_logloss"]).all()
            or not raw.loc[raw.tail_count == 0, "tail_logloss"].isna().all()):
        raise ValueError("Missing or invalid metrics. Report the failures before comparing scores.")
    if timed and ((raw[["cold_ms", "repeat_ms", "fit_ms", "predict_ms"]] <= 0).any().any()
                  or not np.allclose(raw.fit_ms + raw.predict_ms, raw.cold_ms)):
        raise ValueError("Invalid timing breakdown")
    if not timed and not raw[TIMES].isna().all().all():
        raise ValueError("Unmarked timing data")
    if (not (raw.support_slots == raw.contexts * np.where(raw.k == 0, raw.n, raw.k)).all()
            or not raw.actual_views.between(1, raw.views).all()
            or (raw.k < 0).any() or (raw.k >= raw.n).any()
            or (raw.unique_support > np.minimum(raw.support_slots, raw.n)).any()
            or not raw[["auc", "ece", "acc"]].apply(lambda x: x.between(0, 1)).all().all()):
        raise ValueError("Invalid resource accounting or probabilities")
    repeats = args["repeats"] if timed else 1
    grid = dict(precision=args["modes"], point=args["points"], rep=list(range(repeats)),
                sample_seed=args["sample_seeds"], seed=[args["seed"]])
    expected = int(np.prod([len(v) for v in grid.values()]))
    index = ["suite", "dataset", "split"]
    if (raw.duplicated(index + list(grid)).any()
            or any(set(raw[k]) != set(values) for k, values in grid.items())
            or not (raw.groupby(index).size() == expected).all()
            or raw[index + SHAPE + ["row_key"]].drop_duplicates().duplicated(index).any()):
        raise ValueError("Unpaired rows, repeated observations or a missing operating point")
    if raw[KEYS + CONFIG].drop_duplicates().duplicated(KEYS + ["point"]).any():
        raise ValueError("Policy changed across repetitions")
    reduced = raw.groupby(KEYS + SHAPE + CONFIG, as_index=False, sort=True)
    df = reduced[metrics + ["unique_support", "tail_logloss"]].median()
    if "selection_sha" in raw:
        # Preserve backward compatibility with pre-a217 jobs. When recorded, every
        # replicate of a given sampling policy must use the identical ordered set.
        sampled = raw.method.str.startswith(("a1_sample_", "t1_codesfold", "t1_codesboth"))
        signatures = raw.loc[sampled, KEYS + ["point", "selection_sha"]].copy()
        if (not signatures.selection_sha.astype(str).str.fullmatch("[0-9a-f]{64}").all()
                or raw.loc[~sampled, "selection_sha"].notna().any()
                or signatures.drop_duplicates().duplicated(KEYS + ["point"]).any()):
            raise ValueError("Missing or inconsistent ordered K selection")
        df = df.merge(signatures.drop_duplicates(), on=KEYS + ["point"], how="left", validate="one_to_one")
    df["slots"] = df.support_slots / df.n
    df["coverage"] = df.unique_support / df.n
    df["support_pairs"] = df.contexts * np.square(np.where(df.k > 0, df.k / df.n, 1.))
    # Exact for one context. Sparse multi-region query visits need a separate trace.
    single = df.contexts == 1
    states = df.support_slots + df.q + df.probes
    df["single_states"] = (states / (df.n + df.q)).where(single)
    df["single_pairs"] = (df.single_states * df.slots).where(single)
    # All views below execute every query. Region-based query routing is excluded.
    all_queries = df.method.str.startswith(("a1_", "am_", "ash_", "acy_", "av_")) | df.method.isin(["dense", "kv", "repr"])
    state_total = (df.support_slots + df.contexts * df.q + df.probes) / (df.n + df.q)
    df["states_per_dense_view"] = state_total.where(all_queries)
    df["pairs_per_dense_view"] = (state_total * df.slots / df.contexts).where(all_queries)
    return df


# ---- Paired summaries
def _pairs(df: pd.DataFrame, refs: list[str]) -> pd.DataFrame:
    """Aggregate a paired seed inside each fold before aggregating folds."""
    result = []
    for point in refs:
        use = df.loc[df.point == point]
        if (not len(use) or use.duplicated(KEYS).any()
                or len(use) != len(df[KEYS].drop_duplicates())):
            raise ValueError(f"No common reference {point}")
        cols = QUALITY + ["tail_logloss", "slots", "support_pairs"]
        timed = "cold_ms" in df
        if timed:
            cols += TIMES
        base = use.set_index(KEYS)[cols].add_prefix("ref_")
        joint = df.join(base, on=KEYS, validate="many_to_one").assign(reference=point)
        for key in QUALITY + ["tail_logloss"]:
            joint["d_" + key] = (joint[key] - joint["ref_" + key]) * (100 if key in ("auc", "acc") else 1)
        for key in ("slots", "support_pairs"):
            joint["ratio_" + key] = joint[key] / joint["ref_" + key]
        if timed:
            for key in ("cold_ms", "repeat_ms", "peak_mib"):
                if not (joint[key] > 0).all():
                    raise ValueError("Non-positive timing or allocation")
                joint["log_speed_" + key] = np.log(joint["ref_" + key] / joint[key])
        result.append(joint)
    return pd.concat(result, ignore_index=True)


GROUP = ["precision", "point", "reference"]
TABLE = ["suite", "family", "strict_source", "dataset"]


def _tables(pairs: pd.DataFrame) -> pd.DataFrame:
    """Retain actual budgets, fold range and paired averages."""
    counts = pairs.groupby(TABLE + GROUP, as_index=False).agg(
        splits=("split", "nunique"), seeds=("sample_seed", "nunique"),
        min_n=("n", "min"), max_n=("n", "max"), observations=("split", "size"),
    )
    cols = [c for c in pairs.select_dtypes("number") if c not in ("sample_seed", "seed")]
    fold = pairs.groupby(TABLE + GROUP + ["split"], as_index=False)[cols].mean()
    tables = fold.groupby(TABLE + GROUP, as_index=False)[cols].mean()
    return tables.merge(counts, on=TABLE + GROUP, validate="one_to_one")


def _summary(group: pd.DataFrame, samples: int) -> dict:
    """Resample complete paired table or provenance-family differences."""
    delta = group.d_auc.to_numpy()
    result = dict(units=len(group), lost_02=int((delta < -.2).sum()), lost_05=int((delta < -.5).sum()),
                  lost_1=int((delta < -1).sum()), wins=int((delta > 0).sum()),
                  median_auc=float(np.median(delta)), worst=float(delta.min()), best=float(delta.max()),
                  worst_name=group.iloc[int(delta.argmin())].dataset, best_name=group.iloc[int(delta.argmax())].dataset,
                  tail_units=int(group.tail_logloss.notna().sum()))
    rng = np.random.default_rng(1789)
    indices = rng.integers(len(group), size=(samples, len(group)))
    for key in ["n", "q", "k", "contexts", "slots", "coverage", "ratio_slots", "ratio_support_pairs",
                "probes", "single_states", "single_pairs", "states_per_dense_view", "pairs_per_dense_view",
                "auc", "ref_auc", "logloss", "ref_logloss", "d_auc", "d_logloss", "d_acc", "d_brier", "d_ece",
                "d_tail_logloss", "cold_ms", "repeat_ms", "peak_mib", "cache_mib",
                "log_speed_cold_ms", "log_speed_repeat_ms", "log_speed_peak_mib"]:
        if key not in group:
            continue
        label = key.removeprefix("log_")
        x = group[key].to_numpy()
        geometric = key.startswith("log_")
        fn = np.exp if geometric else lambda v: v
        result[label] = fn(np.nanmean(x)) if np.isfinite(x).any() else None
        if geometric:
            result["slower_" + key.removeprefix("log_speed_")] = int((x < 0).sum())
        if (key in ("d_auc", "d_logloss", "d_acc") or geometric) and len(x) >= 2:
            lo, hi = fn(np.quantile(x[indices].mean(1), [.025, .975]))
            result[label + "_lo"], result[label + "_hi"] = lo, hi
    return result


def _summarize(tables: pd.DataFrame, samples: int) -> pd.DataFrame:
    """One macro per suite and one optional sensitivity by distinct source."""
    out = []
    for key, frame in tables.groupby(["suite", *GROUP], sort=True):
        out.append(dict(**dict(zip(["scope", *GROUP], key)), **_summary(frame, samples)))
    if set(tables.suite) >= {"talent", "tabarena"}:
        strict = tables[tables.strict_source.astype(bool)]
        for key, frame in strict.groupby(GROUP, sort=True):
            families = frame.groupby("family", as_index=False).mean(numeric_only=True)
            families["dataset"] = families.family
            out.append(dict(scope="strict_source", **dict(zip(GROUP, key)), **_summary(families, samples)))
    return pd.DataFrame(out)


# ---- Export
def main() -> None:
    """Reject cross-run policy changes and store all paired evidence."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", required=True, nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--references", nargs="+", default=["dense/1/0", "dense/4/0"])
    p.add_argument("--samples", type=int, default=20000)
    args = p.parse_args()
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", n) for n in args.runs + [args.out])
            or args.samples < 100 or len(set(args.references)) != len(args.references)):
        p.error("Invalid input names, references or bootstrap count")
    records, headers = zip(*(_read(n) for n in args.runs))
    policy = lambda h: {k: v for k, v in h["args"].items() if k not in ("name", "suite", "shards")}
    if (any(h["hashes"] != headers[0]["hashes"] or policy(h) != policy(headers[0]) for h in headers)
            or len(set(h["args"]["suite"] for h in headers)) != len(headers)):
        raise ValueError("Only distinct suites using the same policy and code may be combined")
    pairs = _pairs(pd.concat(records, ignore_index=True), args.references)
    table = _tables(pairs)
    summary = _summarize(table, args.samples)
    root = RESULTS / args.out
    root.mkdir(exist_ok=False)
    for name, frame in (("pairs", pairs), ("tables", table), ("summary", summary)):
        frame.assign(preloaded=headers[0]["args"].get("preloaded", False)).to_csv(
            root / f"{name}.csv", index=False, mode="x",
        )
    with (root / "config.json").open("x") as fp:
        json.dump(dict(args=vars(args), inputs=headers), fp, indent=2)
    print(f"Saved {len(summary)} summaries for {len(table[TABLE].drop_duplicates())} tables under {root}")


if __name__ == "__main__":
    main()
