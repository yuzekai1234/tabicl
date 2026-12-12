"""Report the same deployed estimators in five prespecified support ranges.

    python scripts/report_selective_lengths.py --runs a219_wall_long_longdev --development --out lengths_242_dev
    python scripts/report_selective_lengths.py --runs a230_wall_long_tabarena a230_wall_long_talent \
        a230_wall_medium_tabarena a230_wall_medium_talent a238_short_tabarena a238_short_talent --out lengths_242

Use selection seed 17 everywhere and the three independently timed repetitions.
This is a comparison across naturally occurring tables, with different feature
counts and query sizes. It does not estimate a causal effect of changing N.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

import study_selective_boundary as boundary
import summarize_selective_scale as scale


# ---- Fixed comparisons and source counts based on the a53 catalog only
EDGES = (4097, 8193, 16384, 32768, 65536)
COUNTS = ((7, 21, 20), (3, 12, 12), (3, 13, 5), (4, 6, 7), (2, 4, 5))
PROFILES = {boundary.PAIRED + key: f"1/{rate}" for key, rate in (("bp1250", 8), ("f25", 4), ("f50", 2))}
REFS = {
    boundary.FULL: "optimized", boundary.STOCK: "official", boundary.PLUS: "fullblend",
    boundary.LATE: "late", boundary.CUT: "cut", boundary.COUNT: "count", boundary.PLAIN: "random",
}


def _band(n: pd.Series) -> np.ndarray:
    if (n < EDGES[0]).any() or n.isna().any():
        raise ValueError("Outside the registered size bands")
    return np.asarray(EDGES)[np.searchsorted(EDGES, n.to_numpy(), side="right") - 1]


def _read(runs: list[str], development: bool) -> tuple[pd.DataFrame, list]:
    parts, meta = [], []
    for name in runs:
        data, head = scale._read(name)
        args = head["args"]
        if (not args["timed"] or args["repeats"] != 3 or 17 not in args["sample_seeds"]
                or args["preloaded"] or args["seed"] != 42 or args["modes"] != ["amp"]
                or args["train_cap"] or args["query_cap"] or not set(boundary.POINTS) <= set(args["points"])
                or (meta and meta[0]["hashes"] != head["hashes"])):
            raise ValueError("All groups need the same sources, timing policy and point coverage")
        rows = data[(data.sample_seed == 17) & data.point.isin(boundary.POINTS)]
        boundary._audit(rows)
        if args["min_train"] == EDGES[0]:
            catalog = pd.read_csv(scale.RESULTS / args["catalog"] / "tables.csv")
            rows, _ = boundary._exclude(rows, catalog)
        parts.append(rows)
        meta.append(head)
    combined = pd.concat(parts, ignore_index=True)
    expected = {"longdev"} if development else {"tabarena", "talent"}
    if set(combined.suite) != expected or combined.duplicated(scale.KEYS + ["point"]).any():
        raise ValueError("Overlapping runs or mixed development and independent suites")
    pairs = scale._pairs(combined, list(REFS))
    paired = pairs[pairs.point.isin(PROFILES)].copy()
    tables = scale._tables(paired)
    tables["profile"] = tables.point.map(PROFILES)
    tables["baseline"] = tables.reference.map(REFS)
    tables["lower"] = _band(tables.min_n)
    if not development:
        unique = tables[scale.TABLE + ["lower"]].drop_duplicates()
        for lower, expected_count in zip(EDGES, COUNTS):
            frame = unique[unique.lower == lower]
            observed = ((frame.suite == "tabarena").sum(), (frame.suite == "talent").sum(),
                        frame.loc[frame.strict_source, "family"].nunique())
            if observed != expected_count:
                raise ValueError(f"Wrong catalog membership for {lower}: {observed}")
    return tables, meta


def _units(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    groups = list(frame.groupby("suite", sort=True))
    if len(groups) == 2:
        strict = frame[frame.strict_source]
        families = strict.groupby("family", as_index=False).mean(numeric_only=True)
        families["dataset"] = families.family
        groups.append(("strict_source", families))
        groups.append(("suite_tasks", frame))
    return groups


def _summarize(tables: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (profile, ref), data in tables.groupby(["profile", "baseline"]):
        if profile != "1/4" and ref not in ("optimized", "official"):
            continue
        large = data[data.lower >= 16384]
        if len(large) < 3:
            raise ValueError("Missing long tables")
        entries = [(str(key), frame) for key, frame in data.groupby("lower")]
        trimmed = large.sort_values(["n", "suite", "dataset"], ascending=[False, True, True]).iloc[2:]
        entries.extend((("all_long", large), ("except_largest_two", trimmed)))
        for label, frame in entries:
            for scope, block in _units(frame):
                metrics = scale._summary(block, 20000)
                speed = block.log_speed_cold_ms > 0.
                metrics.update(
                    faster=int(speed.sum()), joint=int((speed & (block.d_auc >= -.2)).sum()),
                    time_ratio=block.ref_cold_ms.mean() / block.cold_ms.mean(),
                    ref_ms=block.ref_cold_ms.mean(), features=block.d.mean(),
                    worst_loss=float(block.d_logloss.max()),
                )
                out.append(dict(profile=profile, baseline=ref, lower=label, scope=scope, **metrics))
    return pd.DataFrame(out)


def main() -> None:
    """Retain each table and all grouped estimates."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    if not all(re.fullmatch("[A-Za-z0-9_-]+", s) for s in [*args.runs, args.out]):
        p.error("Use study names")
    tables, headers = _read(args.runs, args.development)
    summary = _summarize(tables)
    out = scale.RESULTS / args.out
    out.mkdir(exist_ok=False)
    (out / "config.json").write_text(json.dumps(headers, indent=2))
    tables.to_csv(out / "tables.csv", index=False, mode="x")
    summary.to_csv(out / "summary.csv", index=False, mode="x")
    print("Verified", len(tables[scale.TABLE].drop_duplicates()), "complete tasks")


if __name__ == "__main__":
    main()
