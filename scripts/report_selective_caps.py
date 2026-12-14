"""Evaluate fixed and size-only upper/lower budgets from the same measured grid.

    python scripts/report_selective_caps.py --runs a225_fixed_long_longdev --out caps_234_dev
    python scripts/report_selective_caps.py --runs a230_fixed_long_tabarena \
        a230_fixed_long_talent --out caps_234

Only n is read to pick any operating point. Order and repeat aggregation
are exactly those of summarize_selective_scale. This implementation does
not support interpolating missing budgets or picking a winner by score.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

import summarize_selective_scale as scale


# ---- Enforce literal upper bounds, including at odd lengths
PREFIX = "a1_sample_codespaired_4096_first/1/"
FULL = "t1_codes_first/1/0"
SIZES = (512, 1024, 2048, 4096, 8192)
BENCHMARKS = ("quarter", "cap4096", "cap8192", "floor8192", *[f"k{size}" for size in SIZES])


def _policy(n: pd.Series, mode: str) -> pd.Series:
    """Choose the point ID before any score, time or label is read."""
    quarter = (n + 3) // 4
    if not n.ge(16384).all() or mode not in BENCHMARKS:
        raise ValueError("Only registered long tables and policies are supported")
    if mode.startswith("k"):
        return pd.Series(mode[1:], index=n.index)
    if mode == "quarter":
        return pd.Series("f25", index=n.index)
    cap = mode.startswith("cap")
    value = mode.removeprefix("cap").removeprefix("floor")
    change = (quarter > int(value)) if cap else (quarter < int(value))
    return pd.Series(np.where(change, value, "f25"), index=n.index)


def _choose(rows: pd.DataFrame) -> pd.DataFrame:
    keys = scale.KEYS
    if rows.duplicated([*keys, "point"]).any():
        raise ValueError("Need a single median for each observed point")
    full = rows[rows.point == FULL].copy()
    if len(full) != len(rows[keys].drop_duplicates()) or not len(full):
        raise ValueError("Every split must have its own full observation")
    selected = [full.assign(measured=FULL, point="full")]
    for rule in BENCHMARKS:
        lookup = full[keys + ["n"]].copy()
        lookup["point"] = PREFIX + _policy(lookup.n, rule)
        sample = lookup.merge(rows, on=keys + ["n", "point"], how="left", validate="one_to_one")
        tail = sample.point.str.rsplit("/", n=1).str[-1]
        k = pd.to_numeric(tail, errors="coerce").fillna((sample.n + 3) // 4).astype(int)
        if (not sample.support_slots.eq(k).all() or not sample.k.eq(k).all()
                or not sample.contexts.eq(1).all() or not sample.probes.eq(0).all()
                or (2 * k > sample.n).any()
                or not sample.selection_sha.astype(str).str.fullmatch("[0-9a-f]{64}").all()):
            raise ValueError(f"Missing or inconsistent observations for {rule}")
        selected.append(sample.assign(measured=sample.point, point=rule))
    data = pd.concat(selected, ignore_index=True)
    if data[data.point != "full"].groupby([*keys, "k"]).selection_sha.nunique().gt(1).any():
        raise ValueError("The same budget used different active rows")
    return data


def main() -> None:
    """Export only empirical observations for the predeclared envelope."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", v) for v in [*args.runs, args.out]):
        parser.error("Invalid run name")
    items, headers = zip(*(scale._read(run) for run in args.runs))
    specs = [{k: v for k, v in h["args"].items() if k not in ("suite", "name", "shards")} for h in headers]
    if (any(h["hashes"] != headers[0]["hashes"] for h in headers) or any(s != specs[0] for s in specs)
            or specs[0]["train_cap"] or specs[0]["query_cap"] or specs[0]["modes"] != ["amp"]
            or len(set(h["args"]["suite"] for h in headers)) != len(headers)):
        raise ValueError("Inconsistent raw settings")
    measured = _choose(pd.concat(items, ignore_index=True))
    pairs = scale._pairs(measured, ["full", "quarter", "k8192"])
    tables = scale._tables(pairs)
    summary = scale._summarize(tables, 20000)
    dst = scale.RESULTS / args.out
    dst.mkdir(exist_ok=False)
    (dst / "config.json").write_text(json.dumps(headers, indent=2))
    for tag, frame in (("pairs", pairs), ("tables", tables), ("summary", summary)):
        frame.to_csv(dst / f"{tag}.csv", mode="x", index=False)
    print(f"Evaluated {len(tables)} table comparisons from {len(measured)} measured selections")


if __name__ == "__main__":
    main()
