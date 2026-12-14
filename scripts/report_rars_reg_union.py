"""Complete paired continuous benchmark. Reject any partial or mixed archive.

    python scripts/report_rars_reg_union.py --panel check --out check_union
    python scripts/report_rars_reg_union.py --out final_union

Run on A800 in the isolated worktree deployment. In "paired.csv" all signs
are positive for an improvement. Historical summary columns retain their
original convention, e.g. signed_pct > 0 means more error than Full.
"""

from __future__ import annotations

import argparse
from typing import Iterator

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from _rars_reg_data import SEEDS, Task, file_hash, outcomes, score
from _rars_reg_run import PROTOCOLS, destination, read_result
from _rars_reg_union_audit import audit, workload
from predict_rars_continuous import ABLATIONS, ARMS
from report_rars_regression import EXTRAS, STAGES, _aggregate, _export, _gmean, _ratio, _scopes, _summaries, _wins
from study_rars_reg_bank import ROOT
from study_rars_reg_union import FOLDER, history

UNIT = ["suite", "protocol", "name"]
BASIC = [
    ("late", "fixed"), ("matched", "proposed"), ("late", "proposed"), ("subset", "write"),
    ("previous", "proposed"), ("full", "proposed"), ("previous_fixed", "fixed"),
    ("previous_late", "new_old_fixed"), ("previous_late", "late"),
]
PAIRS = BASIC + [
    ("previous_late", "previous"), ("previous_matched", "previous"),
    ("previous", "previous_current"), ("previous", "new_old_fusion"), ("previous_current", "proposed"),
    ("new_old_fusion", "proposed"), ("previous_write", "write"), ("late", "previous_fixed"),
    ("late", "matched"), ("fixed", "proposed"), ("previous_late", "proposed"),
    ("subset", "late"), ("write", "proposed"), ("subset", "proposed"), ("reader", "proposed"),
    ("full", "write"), ("full", "subset"), ("full", "previous"), ("full", "late"), ("full", "reader"),
]
for tag in ABLATIONS:
    PAIRS.extend([(tag, "proposed"), (tag+"_fixed", "fixed"), ("late", tag+"_fixed"), (tag+"_write", "write")])


# ---- Archived means to raw-scale outcomes. Use official duplicate handling for Full and localized.
def _records(jobs: list[Task], protocols: list[str], registry: list[dict]) -> Iterator[dict]:
    files = {(r["suite"], r["name"], r["split"], r["protocol"], r["part"]): r for r in registry}
    if len(files) != len(registry):
        raise ValueError("Duplicated trial")
    for task in jobs:
        truth = outcomes(task)
        sd = truth.std()
        for protocol in protocols:
            for part in ("reference", *map(str, SEEDS)):
                row = files.pop((task.suite, task.name, task.split, protocol, part))
                path = (history(task, protocol, part) if part == "reference"
                        else destination(FOLDER, task, protocol, part))
                if file_hash(path) != row["sha256"]:
                    raise ValueError(("Changed after audit", path))
                meta, pred = read_result(path)
                for tag, y_pred in pred.means.items():
                    costs, work = pred.bills[tag], workload(pred, tag)
                    matrix = sum(costs.values())
                    extended = matrix + work["solve"] + work["triangular"] + work["eigen"]
                    tree = sum(work[k] for k in ("boost_hist_proxy", "boost_read_proxy", "extra_feature_proxy",
                                                  "extra_read_bound"))
                    deep = meta["k"] if costs.get("icl", 0) else 0
                    pairs = (deep + meta["q"]) * deep
                    if tag == "localized":
                        deep = pred.diagnostics["neighbors"]
                        pairs = meta["q"] * (deep + 1) * deep
                    if "extra_icl" in costs:
                        pairs *= 2
                    metric = score(y_pred, truth)
                    yield dict(suite=task.suite, name=task.name, split=task.split, protocol=protocol,
                               method=tag, trial=part, n=meta["n"], q=meta["q"], d=meta["d"], k=meta["k"],
                               views=meta["views"], requested=meta["requested"], view_dim=pred.features[0],
                               nrmse=metric["rmse"]/sd if sd > 0. else np.nan,
                               matrix=matrix, extended=extended, stress=extended+32*tree,
                               deep=deep, pairs=pairs, **metric, **{k: costs.get(k, 0) for k in STAGES},
                               **{k: work[k] for k in EXTRAS})
    if files:
        raise ValueError("Unused trial")


def _official(
    raw: pd.DataFrame, arms: tuple[str, ...] = ARMS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Use the exact same comparison set and rank as the earlier four-way main table.
    if set(raw.method) != {"full", "localized", *arms}:
        raise ValueError("Incomplete archive")
    old = raw.assign(method=raw.method.replace({"proposed": "ours"}))
    tables = _aggregate(old)
    if (tables.folds != np.where(tables.suite == "tabarena", 30, 1)).any():
        raise ValueError("Missing folds")
    summary, _ = _summaries(tables)
    for frame in (tables, summary):
        frame["method"] = frame.method.replace({"ours": "proposed"})
    stages = ["full_matrix", "matrix", "extended", "stress", *STAGES, *EXTRAS]
    resources = tables.groupby(["suite", "protocol", "method"], as_index=False)[stages].sum()
    for key in ("matrix", "extended", "reader", "write", "icl", "extra_icl"):
        resources[key+"_pct"] = 100. * resources[key] / resources.full_matrix
    return tables, summary, resources


# ---- Paired error summaries. Average three scores and then splits *before* ratios.
def _vectors(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> dict[str, np.ndarray]:
    return dict(rmse_pct=100.*(1.-_ratio(b, a)), bounded_pct=100.*(a-b)/np.where(np.maximum(a, b) > 0.,
                np.maximum(a, b), 1.), r2=d-c)


def _stats(x: np.ndarray, boot: np.ndarray, name: str) -> dict:
    m = len(x)
    spread = x[boot].mean(1)
    lo, hi = np.quantile(spread, [.025, .975])
    loo = (x.sum()-x)/(m-1) if m > 1 else x
    result = dict(delta=x.mean(), median=np.median(x), low=lo, high=hi, worst=x.min(),
                  best=x.max(), loo_low=loo.min(), loo_high=loo.max())
    return {name+"_"+k: v for k, v in result.items()}


def _paired(tables: pd.DataFrame, pairs: list[tuple] | None = None) -> pd.DataFrame:
    pairs = PAIRS if pairs is None else pairs
    rng = np.random.default_rng(20261213)
    records = []
    for (suite, proto), data in tables.groupby(["suite", "protocol"]):
        for scope, frame in _scopes(data):
            rmse = frame.pivot(index="name", columns="method", values="rmse")
            r2 = frame.pivot(index="name", columns="method", values="r2")
            if rmse.isna().any().any() or r2.isna().any().any():
                raise ValueError("Unmatched trial")
            n = len(rmse)
            boot = rng.integers(0, n, (30000, n), dtype=np.int32)
            for ctrl, arm in pairs:
                a, b = rmse[ctrl].to_numpy(), rmse[arm].to_numpy()
                win, tie, lose = _wins(b, a)
                p = binomtest(win, win+lose).pvalue if win+lose else 1.
                vectors = _vectors(a, b, r2[ctrl].to_numpy(), r2[arm].to_numpy())
                ratio = _ratio(b, a)
                records.append(dict(suite=suite, protocol=proto, scope=scope, control=ctrl, method=arm,
                                    tables=n, wins=win, ties=tie, losses=lose, sign_p=p,
                                    median_ratio=np.median(ratio), geometric_ratio=_gmean(ratio),
                                    worst=rmse.index[ratio.argmax()], best=rmse.index[ratio.argmin()],
                                    **{k: v for name, x in vectors.items() for k, v in _stats(x, boot, name).items()}))
    return pd.DataFrame(records)


def _decomposition(tables: pd.DataFrame) -> pd.DataFrame:
    """Split the deployed change into prediction and width effects on a common scale."""
    data = tables[UNIT].drop_duplicates().sort_values(UNIT).set_index(UNIT)
    for metric in ("rmse", "r2"):
        block = tables.pivot(index=UNIT, columns="method", values=metric)
        y00, y10, y01, y11 = (block[t] for t in ("late", "fixed", "matched", "proposed"))
        scale = -100. / y00.where(y00 != 0, 1.) if metric == "rmse" else 1.
        main0, main1 = (y10-y00)*scale, (y11-y01)*scale
        weight0, weight1 = (y01-y00)*scale, (y11-y10)*scale
        effects = dict(direct_w0=main0, direct_w1=main1, width_p0=weight0, width_p1=weight1,
                       interaction=main1-main0, write=(main0+main1)/2, weight=(weight0+weight1)/2,
                       total=(y11-y00)*scale)
        if not np.allclose(effects["weight"] + effects["write"], effects["total"], rtol=0, atol=1.e-11):
            raise ValueError("Prediction and weight effects fail to telescope")
        for tag, vector in effects.items():
            data[metric+"_"+tag] = vector
    return data.reset_index()


def _stability(
    raw: pd.DataFrame, pairs: list[tuple] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Show full repeat, fold and seed results without treating dependent draws as iid."""
    pairs = BASIC if pairs is None else pairs
    means = ["n", "rmse", "r2", "mae", "matrix"]
    keys = [*UNIT, "method", "split"]
    folds = raw.groupby(keys, as_index=False)[means].mean()
    ta = folds[folds.suite == "tabarena"]
    frames = []
    for seed in map(str, SEEDS):
        frames.append(("trial", seed, raw[raw.trial.isin([seed, "reference"])]))
    frames.extend(("repeat", k, dataset) for k, dataset in ta.groupby(ta.split.str.extract(r"r(\d+)f", expand=False)))
    frames.extend(("fold", k, dataset) for k, dataset in ta.groupby("split"))
    records, individual = [], []
    for level, unit, data in frames:
        by = data.groupby([*UNIT, "method"], as_index=False)[means].mean()
        for (suite, proto), frame in by.groupby(["suite", "protocol"]):
            rmse = frame.pivot(index="name", columns="method", values="rmse")
            r2 = frame.pivot(index="name", columns="method", values="r2")
            for control, arm in pairs:
                a, b = rmse[control].to_numpy(), rmse[arm].to_numpy()
                win, tie, lose = _wins(b, a)
                changes = _vectors(a, b, r2[control].to_numpy(), r2[arm].to_numpy())
                common = dict(suite=suite, protocol=proto, level=level, control=control, method=arm)
                records.append(dict(**common, key=unit, tables=len(rmse), wins=win, ties=tie, losses=lose,
                                    **{k: v.mean() for k, v in changes.items()}))
                for i, name in enumerate(rmse.index):
                    individual.append(dict(**common, name=name, value=changes["rmse_pct"][i],
                                           win=int(b[i] < a[i]), loss=int(b[i] > a[i])))
    details = pd.DataFrame(individual)
    persistence = details.groupby([*UNIT, "control", "method", "level"], as_index=False).agg(
        units=("value", "size"), wins=("win", "sum"), losses=("loss", "sum"), delta=("value", "mean"),
        worst=("value", "min"), best=("value", "max"))
    persistence["ties"] = persistence.units - persistence.wins - persistence.losses
    return folds, pd.DataFrame(records), persistence


# ---- Report immutable tables and original file receipts
def main() -> None:
    """Read outcomes only for a verified full panel. No mutation of any model archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("check", "formal"), default="formal")
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError(args.out)
    jobs, receipts, manifest = audit(args.panel, args.protocols)
    print("scoring", len(receipts), flush=True)
    draws = pd.DataFrame(_records(jobs, args.protocols, receipts))
    tables, summary, resources = _official(draws)
    print("verified and summarized", len(draws), "scores", flush=True)
    splits, stability, persistence = _stability(draws)
    frames = dict(receipts=pd.DataFrame(receipts), draws=draws, splits=splits, tables=tables, summary=summary,
                  paired=_paired(tables), resources=resources, stability=stability, persistence=persistence,
                  decomposition=_decomposition(tables))
    _export(ROOT / args.out, frames, manifest)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
