"""Cross-check the source interventions against the registered primary reader.

    python scripts/report_selective_mechanisms.py --native a220_trace \
        --channels a228_dev --boost a229_dev --out mechanisms_233_dev
    python scripts/report_selective_mechanisms.py --native a230_trace --channels a228_channels \
        --boost a229_boost --local a230_local --out mechanisms_233

Use the common three support selections and all test rows. Identify
conditions by both study and arm. For example "boost.fullblend" combines
the full neural estimator with an N-row XGBoost model; "native.fullblend"
uses the original shallow readout. Never average these estimators together.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

import study_selective_native as native
import summarize_selective_scale as scale


# ---- Primary differences and same-estimator integrity checks
KEYS = [*native.INDEX, "row_key", "sample_seed", "active_sha"]
QUALITY = [*scale.QUALITY, "tail_logloss"]
SEEDS = [17, 71, 209]
CHANNELS = ("permuted", "one", "two", "lookup", "trees", "pool", "nopool", "noorder", "noties")
EXTERNAL = ("shallow", "fullblend", "bareN", "lateN", "writeN", "lateU", "writeU", "switchU")
MAIN = ("dual", "late", "fullblend", "shallow", "subset", "columns", "both", "shift", "global", "delta")
LOCAL = ("dual", "late", "fullblend", "shallow", "subset", "columns", "both", "shift")
REQUIRED = {
    "native": MAIN,
    "channels": ("dual", "late", *CHANNELS),
    "boost": ("dual", "late", *EXTERNAL),
    "local": LOCAL,
}


def _load(role: str, name: str) -> tuple[dict[str, pd.DataFrame], dict]:
    rows, meta = native._read(name)
    cfg = meta["args"]
    if (cfg["reader"] != "paired" or cfg["encoder"] != "first" or cfg["seed"] != 42
            or cfg["memory"] != ("local" if role == "local" else "wide") or cfg["selectors"] != ["sample"]
            or list(cfg["sample_seeds"])[:3] != SEEDS or "1/4" not in cfg["profiles"]):
        raise ValueError(f"Unexpected setup for {role}")
    subset = rows[(rows.profile == "1/4") & rows.trial.isin(SEEDS)].rename(columns={"trial": "sample_seed"})
    dense = rows[rows.strategy == "dense"].copy()
    if dense.duplicated(native.INDEX).any() or not np.isfinite(rows[scale.QUALITY]).all().all():
        raise ValueError("Invalid full table statistics")
    frames = {}
    for tag in REQUIRED[role]:
        part = subset[subset.strategy == f"sample_{tag}"].copy()
        if (len(part) != len(dense) * len(SEEDS) or part.duplicated([*native.INDEX, "sample_seed"]).any()
                or not np.array_equal(part.selected, ((part.n + 3) // 4))):
            raise ValueError(f"Missing controls or invalid K in {role}.{tag}")
        frames[f"{role}.{tag}"] = part
    # Match the single dense score for each split to the common draws. K
    # here identifies a paired selection only, never its actual dense budget.
    ids = frames[f"{role}.dual"][KEYS]
    full = dense.drop(columns=["active_sha", "trial"]).merge(
        ids, on=[*native.INDEX, "row_key"], validate="one_to_many", how="inner",
    )
    if len(full) != len(ids):
        raise ValueError("Unmatched full scores")
    frames[f"{role}.dense"] = full
    return frames, meta


def _align(main: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """One score at an identical ordered support set, split, shape and selection seed."""
    fields = KEYS + [*scale.SHAPE]
    expected = main.set_index(fields).index
    actual = other.set_index(fields)
    if (not expected.is_unique or not actual.index.is_unique or len(expected) != len(actual)
            or len(expected.difference(actual.index))):
        raise ValueError("Inconsistent row ordering, seed, task shape or query split")
    return actual.reindex(expected).reset_index()


def _audit(frames: dict[str, pd.DataFrame], headers: dict) -> pd.DataFrame:
    rows = []
    for role, meta in headers.items():
        if role == "native":
            continue
        known = headers["native"]["hashes"]
        if any(meta["hashes"].get(k) != v for k, v in known.items() if not k.endswith("step-128.ckpt")):
            raise ValueError("Source or checkpoint changed across mechanism studies")
        arms = ("subset", "columns", "dense") if role == "local" else ("dual", "late", "dense")
        for arm in arms:
            a, b = frames["native." + arm], frames[role + "." + arm]
            part = b[KEYS].copy().assign(role=role, arm=arm)
            for column in QUALITY:
                if not a[column].isna().equals(b[column].isna()):
                    raise ValueError("Different metric availability")
                part["gap_" + column] = (a[column] - b[column]).abs()
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


def _contrast(a: pd.DataFrame, b: pd.DataFrame, point: str, reference: str) -> pd.DataFrame:
    part = a.copy()
    for key in QUALITY:
        part["ref_" + key] = b[key]
        part["d_" + key] = (a[key] - b[key]) * (100 if key in ("auc", "acc") else 1)
    return part.assign(
        point=point, reference=reference, precision="amp", slots=part.fraction,
        single_states=part.state_ratio, single_pairs=part.total_pairs,
    )


# ---- Keep the preserved query-side predictor explicit in every comparison
def _grid(local: bool) -> dict[str, list[str]]:
    external = ["boost." + name for name in EXTERNAL]
    channels = ["channels." + name for name in CHANNELS]
    controls = ["native." + name for name in MAIN[1:]] + external + channels
    grid = {
        "native.dual": list(controls),
        "channels.two": ["channels.one"],
        "channels.lookup": ["channels.trees", "native.late"],
        "channels.trees": ["native.late"],
        "boost.writeN": ["boost.lateN", "boost.fullblend"],
        "boost.writeU": ["boost.lateU", "boost.switchU"],
        "boost.switchU": ["native.late"],
        "native.fullblend": ["boost.fullblend"],
    }
    if local:
        grid["native.dual"].append("local.dual")
        grid["native.both"] = ["local.both"]
        grid["local.dual"] = ["local.late", "local.shallow", "local.fullblend", "channels.lookup"]
    for point in [*controls, "native.dual", *(["local." + x for x in LOCAL] if local else [])]:
        grid.setdefault(point, []).append("native.dense")
    return grid


def main() -> None:
    """Verify row hashes and export full comparisons on the same seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in REQUIRED:
        parser.add_argument("--" + name, required=name != "local")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", v) for v in vars(args).values() if v is not None):
        parser.error("Use unique, simple result names")
    raw, headers = {}, {}
    for role in REQUIRED:
        name = getattr(args, role)
        if name:
            frames, headers[role] = _load(role, name)
            raw.update(frames)
    data = {name: _align(raw["native.dual"], frame) for name, frame in raw.items()}
    parity = _audit(data, headers)
    print("Maximum absolute gaps for repeated arms")
    print(parity.groupby(["role", "arm"])[["gap_" + k for k in QUALITY]].max().to_string())
    pairs = pd.concat([
        _contrast(data[tag], data[ref], tag, ref)
        for tag, references in _grid(bool(args.local)).items() for ref in references
    ], ignore_index=True)
    tables, summaries = [], []
    for flag, group in pairs.groupby(pairs.n >= 16384):
        band = "long" if flag else "medium"
        block = scale._tables(group)
        tables.append(block.assign(band=band))
        summaries.append(scale._summarize(block, 20000).assign(band=band))
    dst = native.RUNS / args.out
    dst.mkdir(exist_ok=False)
    (dst / "config.json").write_text(json.dumps(headers, indent=2))
    for key, frame in (
        ("parity", parity), ("pairs", pairs), ("tables", pd.concat(tables)), ("summary", pd.concat(summaries)),
    ):
        frame.to_csv(dst / f"{key}.csv", mode="x", index=False)
    print("Compared", len(data["native.dual"]), "fold/seed observations at", dst)


if __name__ == "__main__":
    main()
