"""Attribute nested cross-fit data increments to the write and readout paths.

    python scripts/report_rars_read_paths.py --out uj_paths
    python scripts/report_rars_read_paths.py --docs --out uj_paths_replay

Consumes only the table-level ledgers from both validated access studies.
See docs/rars_read_paths_protocol.md for the estimand and qualifications.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ---- Independent fixed-output factorial with two choices of order
BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "results" / "unified"
CLASS = BASE / "results" / "value" / "union_access" / "report"
REG = ROOT / "uj_access"
DOSES = (25, 50, 100)
PAIRS = ((25, 50), (50, 100), (25, 100))
SEED = 1273489
SAMPLES = 20_000


def _decompose(aa: np.ndarray, ba: np.ndarray, ab: np.ndarray, bb: np.ndarray) -> dict[str, np.ndarray]:
    """Return per-table treatment effects, preserving a common unit on the four corners."""
    values = np.stack((aa, ba, ab, bb), axis=0)
    if values.ndim != 2 or values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError("Empty, malformed or non-finite factorial")
    w_low, w_high = ba-aa, bb-ab
    o_low, o_high = ab-aa, bb-ba
    write = .5*(w_low+w_high)
    output = .5*(o_low+o_high)
    interaction = w_high-w_low
    np.testing.assert_allclose(write+output, bb-aa, atol=1.e-10, rtol=1.e-12)
    np.testing.assert_allclose(interaction, o_high-o_low, atol=1.e-10, rtol=1.e-12)
    return dict(total=bb-aa, write_low=w_low, write_high=w_high, output_low=o_low, output_high=o_high,
                write=write, output=output, interaction=interaction)


def _scale(metric: str, reference: np.ndarray) -> float | np.ndarray:
    if metric == "rmse":
        if not (reference > 0.).all() or not np.isfinite(reference).all():
            raise ValueError("RMSE requires positive table denominators")
        return -100./reference
    return {"acc": 100., "logloss": -1., "auc": 1., "r2": 1.}[metric]


def _key(w: int, o: int, regression: bool) -> str:
    if w != o:
        return f"w{w}_o{o}"
    return f"p{w}_fixed" if regression else f"p{w}_proposed"


def _effects(frame: pd.DataFrame, metric: str, info: dict) -> list[pd.DataFrame]:
    if frame.index.has_duplicates or frame.empty:
        raise ValueError("Expected unique table identifiers")
    reg = metric in ("rmse", "r2")

    def cell(w: int, o: int) -> np.ndarray:
        return frame[_key(w, o, reg)].to_numpy(dtype=float)

    data = []
    for a, b in PAIRS:
        scale = _scale(metric, cell(a, a))
        corners = [cell(w, o)*scale for w, o in ((a, a), (b, a), (a, b), (b, b))]
        data.append(pd.DataFrame({**info, "metric": metric, "name": frame.index, "start": a, "end": b,
                                  "scale": scale, **_decompose(*corners)}))
    return data


def _switch(frame: pd.DataFrame, metric: str, info: dict) -> list[pd.DataFrame]:
    data = []
    reg = metric in ("rmse", "r2")
    for o in DOSES:
        ref = frame[f"p{o}_late"].to_numpy()
        for w in DOSES:
            val = frame[_key(w, o, reg)].to_numpy()
            data.append(pd.DataFrame({**info, "name": frame.index, "metric": metric, "write_access": w,
                                      "output_access": o, "gain": _scale(metric, ref)*(val-ref)}))
    return data


# ---- Paired uncertainty over tables, never over correlated draws
def _statistics(x: np.ndarray, indices: np.ndarray) -> dict:
    if not np.isfinite(x).all():
        raise ValueError("Non-finite table effect")
    n = len(x)
    wins, losses = int((x > 1.e-12).sum()), int((x < -1.e-12).sum())
    lo, hi = np.quantile(x[indices].mean(axis=1), [.025, .975])
    leave = (x.sum()-x)/(n-1) if n > 1 else np.full(n, np.nan)
    return dict(tables=n, mean=x.mean(), median=np.median(x), low=lo, high=hi, wins=wins, ties=n-wins-losses,
                losses=losses, leave_min=leave.min(), leave_max=leave.max())


def _summaries(data: pd.DataFrame, keys: list[str], terms: list[str]) -> pd.DataFrame:
    prefix = ["task", "suite", "protocol", "metric", *keys]
    rows = []
    for factors, part in data.groupby(prefix, sort=True):
        for scope, subset in (("all", part), ("long", part[part.n >= 16384]), ("short", part[part.n < 16384])):
            if subset.empty:
                continue
            if not subset.name.is_unique:
                raise ValueError("Repeated table")
            subset = subset.sort_values("name")
            indices = np.random.default_rng(SEED).integers(len(subset), size=(SAMPLES, len(subset)), dtype=np.int32)
            for term in terms:
                rows.append(dict(**dict(zip(prefix, factors, strict=True)), scope=scope, term=term,
                                 **_statistics(subset[term].to_numpy(), indices)))
    return pd.DataFrame(rows)


def _panels(tables: pd.DataFrame, task: str) -> list[tuple[pd.DataFrame, str, dict]]:
    output = []
    for suite, (nc, nr) in {"tabarena": (38, 13), "talent": (200, 100)}.items():
        rows = tables[tables.suite == suite]
        if task == "classification":
            part = rows.set_index("dataset", verify_integrity=True)
            if len(part) != nc:
                raise ValueError("Incomplete classification panel")
            for metric in (["acc", "auc", "logloss"] if suite == "tabarena" else ["acc"]):
                sel = part[part.c == 2] if metric == "auc" else part[part.c > 2] if metric == "logloss" else part
                if len(sel) != {"acc": nc, "auc": 30, "logloss": 8}[metric]:
                    raise ValueError("Changed metric membership")
                suffix = "_"+metric
                scores = sel.loc[:, sel.columns.str.endswith(suffix)].copy()
                scores.columns = scores.columns.str.removesuffix(suffix)
                scores["n"] = sel.n
                output.append((scores, metric, dict(task=task, suite=suite, protocol="single")))
        else:
            for protocol in ("paper", "single"):
                part = rows[rows.protocol == protocol]
                n = part.groupby("name").n
                if len(n) != nr or n.nunique().ne(1).any():
                    raise ValueError("Missing table or inconsistent training count")
                for metric in ("rmse", "r2"):
                    scores = part.pivot(index="name", columns="method", values=metric)
                    scores["n"] = n.first()
                    output.append((scores, metric, dict(task=task, suite=suite, protocol=protocol)))
    return output


def main() -> None:
    """Save complete crossed ledgers and table-paired effect summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier():
        parser.error("Use a new local report name")
    effects, switches = [], []
    for task, folder in (("classification", CLASS), ("regression", REG)):
        src = BASE / "docs" / "rars_unified" / ("read_"+task) if args.docs else folder
        tables = pd.read_csv(src / "tables.csv", float_precision="round_trip")
        for scores, metric, info in _panels(tables, task):
            a = _effects(scores, metric, info)
            b = _switch(scores, metric, info)
            for result in a+b:
                result["n"] = result.name.map(scores.n)
                if result.n.isna().any():
                    raise ValueError("Missing training count")
            effects.extend(a)
            switches.extend(b)
    tables = pd.concat(effects, ignore_index=True)
    toggles = pd.concat(switches, ignore_index=True)
    cols = ["total", "write_low", "write_high", "output_low", "output_high", "write", "output", "interaction"]
    summary = _summaries(tables, ["start", "end"], cols)
    switched = _summaries(toggles, ["write_access", "output_access"], ["gain"])
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    for name, df in {"tables": tables, "switches": toggles, "summary": summary, "switched": switched}.items():
        df.to_csv(out / (name+".csv"), index=False)
        print(name, len(df))


if __name__ == "__main__":
    main()
