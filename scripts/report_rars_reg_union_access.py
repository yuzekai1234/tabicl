"""Nested regression report at the locked joint operator, A800.

    python scripts/report_rars_reg_union_access.py --sources uj_single uj_paper --out uj_access

Never pool protocol scores. Cross cells use the output dose's native width
weights, and are compared with the matching fixed-weight diagonal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from _rars_reg_access_audit import audit
from _rars_reg_data import SEEDS, Task, file_hash, outcomes, score
from _rars_reg_run import destination, read_result
from report_rars_reg_union import UNIT, _official, _paired, _stability
from report_rars_regression import EXTRAS, STAGES, _export, _scopes, _wins
from study_rars_reg_access import ACCESS
from study_rars_reg_bank import ROOT
from study_rars_reg_union_access import ARMS, CORE, FOLDER, work

HISTORY = ("proposed", "late", "fixed", "write", "reader", "previous")
INCREMENTS = ((25, 50), (50, 100), (25, 100))


# ---- Reuse original scores only after verifying both archives and their matching supports
def _load(folder: Path) -> tuple[dict, pd.DataFrame]:
    meta = json.loads((folder / "manifest.json").read_text())
    if meta["panel"] != "formal" or meta["splits"] != 490:
        raise ValueError("Missing formal splits")
    for name in ("draws.csv", "receipts.csv"):
        if file_hash(folder / name) != meta["artifacts"][name]:
            raise ValueError("Changed primary archive")
    data = pd.read_csv(folder / "receipts.csv", dtype={"part": str, "split": str})
    return meta, data[data.part != "reference"]


def _records(jobs: list[Task], protocols: list[str], receipts: pd.DataFrame) -> Iterator[dict]:
    index = receipts.set_index([*UNIT, "split", "part"], verify_integrity=True)
    for task in jobs:
        truth = outcomes(task)
        scale = truth.std()
        for proto in protocols:
            for part in map(str, SEEDS):
                uid = (task.suite, proto, task.name, task.split, part)
                path = destination(FOLDER, task, proto, part)
                if file_hash(path) != index.loc[uid, "sha256"]:
                    raise ValueError("Changed file after verification")
                info, pred = read_result(path)
                for tag, values in pred.means.items():
                    metric = score(values, truth)
                    charges = pred.bills[tag]
                    measurements, projection, native, donor = work(pred.diagnostics, tag)
                    measurements.update(projection)
                    matrix = sum(charges.values())
                    if (measurements["matmul"] != charges.get("reader", 0) + charges.get("write", 0)
                            or donor != bool(charges.get("extra_icl", 0)) or native != bool(charges.get("icl", 0))):
                        raise ValueError(("Accounting discrepancy", tag))
                    extended = matrix + sum(measurements[k] for k in ("solve", "triangular", "eigen"))
                    tree = sum(measurements[k] for k in ("boost_hist_proxy", "boost_read_proxy",
                                                         "extra_feature_proxy", "extra_read_bound"))
                    deep = len(pred.ids) if native else 0
                    pairs = (deep + len(truth))*deep*(1 + int(donor))
                    yield dict(suite=task.suite, name=task.name, split=task.split, protocol=proto, method=tag,
                               trial=part, n=info["n"], q=len(truth), k=len(pred.ids), d=info["d"],
                               views=info["views"], requested=info["requested"], view_dim=pred.features[0],
                               nrmse=metric["rmse"]/scale, deep=deep, pairs=pairs, matrix=matrix,
                               extended=extended, stress=extended+32*tree, **metric,
                               **{k: charges.get(k, 0) for k in STAGES}, **{k: measurements[k] for k in EXTRAS})


def _join(reports: list[Path], draws: pd.DataFrame) -> pd.DataFrame:
    data = pd.concat([pd.read_csv(r / "draws.csv", dtype={"split": str, "trial": str},
                                 float_precision="round_trip") for r in reports], ignore_index=True)
    keys = [*UNIT, "split", "trial"]
    first = draws[draws.method == "subset"].set_index(keys, verify_integrity=True).sort_index()
    second = data[data.method == "subset"].set_index(keys, verify_integrity=True).sort_index()
    if not first.index.equals(second.index):
        raise ValueError("Incompatible native support")
    for k in ("n", "q", "k", "d", "views", "rmse", "mae", "r2", "matrix"):
        if not np.array_equal(first[k].to_numpy(), second[k].to_numpy()):
            raise ValueError(("Changed raw score or shape", k))
    retain = data[data.method.isin(["full", "localized", *HISTORY])]
    return pd.concat((draws, retain), ignore_index=True)


# ---- Independent contrasts and per-step improvements
def cell(w: int, o: int) -> str:
    """Always use the exact same weight donor as the corresponding crossed treatment."""
    return f"p{w}_fixed" if w == o else f"w{w}_o{o}"


def comparisons() -> tuple[list[tuple], list[tuple]]:
    """Primary controls with independent width donors, followed by all crossed diagnostics."""
    core = []
    for p in ACCESS:
        core.extend([(f"p{p}_late", f"p{p}_fixed"), (f"p{p}_matched", f"p{p}_proposed"),
                     (f"p{p}_late", f"p{p}_proposed"), ("subset", f"p{p}_write")])
    core += [(f"p{a}_proposed", f"p{b}_proposed") for a, b in INCREMENTS]
    core += [(cell(a, 100), cell(b, 100)) for a, b in INCREMENTS]
    more = [(f"p{a}_{x}", f"p{b}_{x}") for a, b in INCREMENTS for x in CORE]
    more += [(x, "p100_"+x) for x in ("proposed", "write", "late", "fixed", "reader")]
    for o in ACCESS:
        more.extend([("full", f"p{o}_proposed"), ("subset", f"p{o}_proposed")])
        for a, b in INCREMENTS:
            more.extend([(cell(a, o), cell(b, o)), (cell(o, a), cell(o, b))])
        for w in ACCESS:
            more.append((f"p{o}_late", cell(w, o)))
    return core, list(dict.fromkeys(core+more))


def increments(tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Count strictly lower table RMSE for each step and both steps jointly."""
    rows, by = [], []
    for (suite, protocol), group in tables.groupby(["suite", "protocol"]):
        for scope, frame in _scopes(group):
            rmse = frame.pivot(index="name", columns="method", values="rmse")
            for name in (*CORE, "fixed_output100", "fixed_write100"):
                keys = [cell(p, 100) if name == "fixed_output100" else cell(100, p)
                        if name == "fixed_write100" else f"p{p}_{name}" for p in ACCESS]
                a, b, c = (rmse[k].to_numpy() for k in keys)
                both = (b < a) & (c < b)
                prev = dict(suite=suite, protocol=protocol, scope=scope, method=name, tables=len(rmse),
                            both=int(both.sum()), weak=int(((b <= a) & (c <= b)).sum()),
                            neither=int(((b >= a) & (c >= b)).sum()), both_worse=int(((b > a) & (c > b)).sum()))
                for label, src, dst in (("first", a, b), ("next", b, c), ("total", a, c)):
                    for stat, value in zip(("wins", "ties", "losses"), _wins(dst, src), strict=True):
                        prev[label+"_"+stat] = value
                rows.append(prev)
                if scope == "all":
                    for i, term in enumerate(rmse.index):
                        by.append(dict(suite=suite, protocol=protocol, method=name, name=term, p25=a[i], p50=b[i],
                                       p100=c[i], first=b[i] < a[i], second=c[i] < b[i], both=both[i]))
    return pd.DataFrame(rows), pd.DataFrame(by)


def main() -> None:
    """Emit one manifest for the requested native protocols after all validations."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not all(k.isidentifier() for k in [args.out, *args.sources]):
        p.error("Local report names only")
    sources = [ROOT / k for k in args.sources]
    prior = [_load(path) for path in sources]
    protocols = [tag for info, _ in prior for tag in info["protocols"]]
    jobs, registry, manifest = audit(protocols)
    files = pd.DataFrame(registry)
    keys = [*UNIT, "split", "part", "seed", "views", "data_sha", "support_sha", "n", "q", "k"]
    expected = pd.concat([f for _, f in prior], ignore_index=True)
    join = files.merge(expected[keys+["sha256"]].rename(columns={"sha256": "main_sha"}),
                       on=[*keys, "main_sha"], validate="1:1")
    if len(join) != len(files) or len(join) != len(expected):
        raise ValueError("Not all requested records match their primary archive")
    print("verified", len(files), flush=True)
    raw = pd.DataFrame(_records(jobs, protocols, files))
    draws = _join(sources, raw)
    tables, summary, resources = _official(draws, ARMS+HISTORY)
    stable, all_pairs = comparisons()
    splits, stability, persistence = _stability(draws, stable)
    frames = dict(receipts=files, draws=draws, splits=splits, tables=tables, summary=summary,
                  resources=resources, paired=_paired(tables, all_pairs), stability=stability, persistence=persistence)
    frames["increments"], frames["by_table"] = increments(tables)
    manifest["main_reports"] = {k.name: file_hash(k / "manifest.json") for k in sources}
    _export(ROOT / args.out, frames, manifest)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
