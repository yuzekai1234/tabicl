"""Check source reuse across public archives and previous benchmark splits.

    python scripts/audit_selective_sources.py --out sources_320

Run in tabicl on A800. Compare feature multisets, not evaluation metrics.
For each candidate duplicate export only overlap numbers. No examples,
individual identifiers, test predictions or class labels are exported.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

import _selective_extension as ext
import _selective_uci as base
import eval_clf as bench


# ---- Test candidates identified from source description, dimensions and names
PAIRS = (("HTRU2", "htru"), ("DryBean", "dry_bean_dataset"))
RESULTS = ext.RESULTS


def _keys(rows: np.ndarray, mode: str) -> Counter:
    """Count row occurrences without rounding away small inputs in the exact test."""
    x = rows.astype("<f4")
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Expected a complete numerical matrix")
    if mode == "sorted":
        x = np.sort(x, axis=1)
    elif mode == "coarse":
        x = np.sort(x.astype(float).round(3), axis=1)
    elif mode != "ordered":
        raise ValueError("Unknown test")
    x[x == 0] = 0.
    return Counter(row.tobytes() for row in x)


def _overlap(name: str, previous: str) -> list[dict]:
    _, a, _, q, _, *_ = ext.load_task(name)
    source = {key: bench._load_talent(previous, key)[0].to_numpy()
              for key in ("train", "val", "test")}
    source["all"] = np.concatenate(list(source.values()))
    if source["all"].shape != (len(a) + len(q), a.shape[1]):
        raise ValueError("Different source dimensions")
    uci = {"train": a.to_numpy(), "query": q.to_numpy(), "all": np.concatenate((a, q))}
    results = []
    for mode in ("ordered", "sorted", "coarse"):
        old = {s: _keys(rows, mode) for s, rows in source.items()}
        for new, x in uci.items():
            vals = _keys(x, mode)
            for part, other in old.items():
                common = sum((vals & other).values())
                hits = sum(count for row, count in vals.items() if row in other)
                results.append(dict(dataset=name, original=previous, mode=mode, archive=new, talent=part,
                                    rows=len(x), distinct=len(vals), old_rows=len(source[part]),
                                    common=common, matches=hits, fraction=common / len(x)))
    return results


def main() -> None:
    """Screen the archived catalog by metadata and confirm known overlaps using feature values."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.out):
        p.error("Use a plain destination")
    file = RESULTS / "a53_catalog/tables.csv"
    tasks = pd.read_csv(file)
    # TALENT splits are about 64/16/20. Consider all catalog tasks, also previously ineligible ones.
    rows = []
    for name, spec in {**base.TASKS, **ext.TASKS}.items():
        pool = tasks[(tasks.features == spec.features) & (tasks.classes == spec.classes)]
        for r in pool.itertuples():
            n = int(r.support + r.query)
            if .74 * spec.rows <= n <= 1.01 * spec.rows:
                rows.append(dict(dataset=name, total=spec.rows, old_rows=n, d=spec.features,
                                 c=spec.classes, suite=r.suite, previous=r.dataset))
    report = pd.DataFrame([row for new, prev in PAIRS for row in _overlap(new, prev)])
    root = RESULTS / args.out
    root.mkdir(exist_ok=False)
    report.to_csv(root / "summary.csv", mode="x", index=False)
    pd.DataFrame(rows).to_csv(root / "candidates.csv", mode="x", index=False)
    meta = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (file, Path(__file__), Path(bench.__file__), Path(ext.__file__))}
    (root / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(report[(report.talent == "all") & (report.archive == "all")].to_string(index=False))


if __name__ == "__main__":
    main()
