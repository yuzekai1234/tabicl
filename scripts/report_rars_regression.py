"""Score complete matched RARS archives on A800 after the method is fixed.

    PYTHONPATH=src:.:scripts python scripts/report_rars_regression.py --out frozen_regression

Use --check-only to verify data, code, draws, shapes and measurements without
accessing query labels. Missing or mixed experiments are errors. No table or
seed is dropped on the basis of outcomes.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from _rars_reg_data import (
    CHECK, CHECKSUM, SEEDS, TUNE, Table, Task, file_hash, inputs, outcomes, score, seed_for, tasks,
)
from _rars_reg_model import select_rows
from _rars_reg_run import PROTOCOLS, SUITES, Prediction, destination, experiment, fingerprint, read_result, requested


# ---- Four-way comparisons are separate from diagnostic arms
PRIMARY = ("full", "subset", "ours", "localized")
CONTROLS = ("prior", "reader", "write_only", "late_only", "matched", "no_refit", "blend25", "blend50", "blend75")
STAGES = ("col", "row", "icl", "decoder", "search", "reader", "write", "extra_icl")
EXTRAS = (
    "solve", "triangular", "eigen", "scalar", "special_items", "sort_items", "search_keys", "topk_items",
    "boost_hist_proxy", "boost_read_proxy", "extra_nodes", "extra_fit_visits", "extra_read_bound",
    "extra_feature_proxy",
)
LONG = 16384
DRAWS = 10000


def _reader_costs(pred: Prediction, method: str) -> Counter:
    if method in ("full", "subset", "localized"):
        return Counter()
    info = pred.diagnostics
    work = Counter(info["reader"]["omitted"])
    work.update(info["reader"]["calibration"])
    if method == "no_refit":
        work.update(info["reader"]["diagnostic"])
    if method not in ("prior", "write_only", "no_refit"):
        work.update(info["reader"]["refit"])
    if method in ("ours", "matched", "write_only", "no_refit"):
        work.update(info["write"])
    return work


def _validate(
    data: Table,
    task: Task,
    protocol: str,
    part: str,
    key: str,
    meta: dict,
    pred: Prediction,
) -> None:
    """Require exact input, support hashes, coverage and comparable backbone costs."""
    n, q = len(data.y), len(data.query)
    expected = dict(n=n, q=q, d=data.x.shape[1], task=asdict(task), requested=requested(task, protocol),
                    data_sha=key, part=part, protocol=protocol, checkpoint=CHECKSUM, precision="fp32")
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError(f"Metadata mismatch in {task} {part}")
    if part == "reference":
        if set(pred.means) != {"full", "localized"} or not np.array_equal(pred.ids, np.arange(n)):
            raise ValueError("Incomplete full support")
        a, b = pred.bills["full"], pred.bills["localized"]
        if any(a[key] != b[key] for key in ("col", "row")) or b["search"] != 2 * n * q * 512 * meta["views"]:
            raise ValueError("Unmatched localized prefix or search charge")
        if pred.diagnostics["neighbors"] != min(32, n):
            raise ValueError("Unexpected query neighborhood")
    else:
        config = meta["config"]
        seed = seed_for(task.name, task.split, int(part))
        divisor = config["denominator"]
        k = (n + divisor - 1) // divisor
        expected_ids = select_rows(data.y, k, seed, config["selection"])
        info = pred.diagnostics
        if (not np.array_equal(expected_ids, pred.ids) or info["seed"] != seed or info["trial"] != int(part)
                or set(pred.means) != {"subset", "ours", *CONTROLS}):
            raise ValueError("Missing arms or wrong ordered rows")
        direct = pred.bills["subset"]
        if set(direct) != {"col", "row", "icl", "decoder"}:
            raise ValueError("The subset must be a literal truncation")
        for method in ("ours", "write_only", "late_only", "matched", "no_refit", "blend25", "blend50", "blend75"):
            if any(pred.bills[method][key] != v for key, v in direct.items()):
                raise ValueError("Unmatched backbone")
        if (not np.isclose(sum(info["coefficients"].values()), 1.) or min(info["coefficients"].values()) < 0
                or not 0. <= info["weight"] <= 1. or info["risk"] < 0 or not 0. <= info["gain"] <= config["gain"]):
            raise ValueError("Invalid calibration")
    if len(set(pred.features)) != 1 or meta["views"] != min(meta["requested"], 2 * pred.features[0]):
        raise ValueError("Incorrect native ensemble size")
    for method, costs in pred.bills.items():
        if set(costs).difference(STAGES):
            raise ValueError("Unreported matrix operation")
        work = _reader_costs(pred, method)
        if costs.get("reader", 0) + costs.get("write", 0) != work["matmul"]:
            raise ValueError("Reader bill mismatch")


def _manifest(
    folder: Path,
    reference: Path,
    jobs: list[Task],
    protocols: list[str],
    sources: tuple[str, ...],
) -> tuple[dict, list[dict]]:
    """Complete a separate label-blind audit before the first score."""
    expected = {"reference": fingerprint(("run_rars_reference.py",)), "trials": fingerprint(sources)}
    backbone = fingerprint(())
    configs, environment, paths = {}, None, []
    for task in jobs:
        table, key = inputs(task)
        for protocol in protocols:
            for part in ("reference", *map(str, SEEDS)):
                kind = "reference" if part == "reference" else "trials"
                path = destination(reference if kind == "reference" else folder, task, protocol, part)
                meta, pred = read_result(path)
                _validate(table, task, protocol, part, key, meta, pred)
                if meta["code"] != expected[kind] or meta["backbone"] != backbone:
                    raise ValueError(f"Execute the source revision matching {path}")
                if configs.setdefault(kind, meta["config"]) != meta["config"]:
                    raise ValueError("Mixed experiment configurations")
                if environment is None:
                    environment = meta["environment"]
                if environment != meta["environment"]:
                    raise ValueError("Inconsistent environment")
                paths.append(dict(suite=task.suite, name=task.name, split=task.split, protocol=protocol,
                                  part=part, file=str(path.relative_to(path.parents[3])), sha256=file_hash(path),
                                  data_sha=key, support_sha=meta["support_sha"]))
    manifest = dict(protocols=protocols, splits=len(jobs), files=len(paths), environment=environment,
                    code=expected, backbone=backbone, checkpoint=CHECKSUM, configs=configs,
                    trials=SEEDS, out=folder.name, reference=reference.name)
    return manifest, paths


def _records(
    folder: Path,
    reference: Path,
    jobs: list[Task],
    protocols: list[str],
    paths: list[dict],
) -> Iterator[dict]:
    checked = iter(paths)
    for task in jobs:
        truth = outcomes(task)
        for protocol in protocols:
            for part in ("reference", *map(str, SEEDS)):
                root = reference if part == "reference" else folder
                path = destination(root, task, protocol, part)
                if file_hash(path) != next(checked)["sha256"]:
                    raise ValueError("File changed since audit")
                meta, pred = read_result(path)
                info = pred.diagnostics
                for method, values in pred.means.items():
                    scores = score(values, truth)
                    costs = pred.bills[method]
                    work = _reader_costs(pred, method)
                    matrix = sum(costs.values())
                    extended = matrix + work["solve"] + work["triangular"] + work["eigen"]
                    workload = (work["boost_hist_proxy"] + work["boost_read_proxy"] + work["extra_feature_proxy"]
                                + work["extra_read_bound"])
                    # An explicit stress test, not an exact count of tree FLOPs.
                    stress = extended + 32 * workload
                    deep = meta["k"] if costs.get("icl", 0) else 0
                    pairs = (deep + meta["q"]) * deep
                    if method == "localized":
                        deep = info["neighbors"]
                        pairs = meta["q"] * (deep + 1) * deep
                    elif method == "matched":
                        pairs *= 2
                    common = dict(suite=task.suite, protocol=protocol, name=task.name, split=task.split,
                                  method=method, trial=part, data_sha=meta["data_sha"],
                                  support_sha=meta["support_sha"], seed=info.get("seed"),
                                  n=meta["n"], q=meta["q"], d=meta["d"], k=meta["k"], views=meta["views"],
                                  view_dim=pred.features[0], requested=meta["requested"],
                                  nrmse=scores["rmse"] / truth.std() if truth.std() else np.nan,
                                  matrix=matrix, extended=extended, stress=stress, deep=deep, pairs=pairs, **scores)
                    if method == "ours":
                        common.update(risk=info["risk"], gain=info["gain"], weight=info["weight"],
                                      weight_sd=info["weight_sd"],
                                      coefficients=json.dumps(info["coefficients"], sort_keys=True))
                    yield dict(**common, **{k: costs.get(k, 0) for k in STAGES}, **{k: work[k] for k in EXTRAS})


# ---- Average trial scores before splits and give every dataset equal weight
def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Handle exact predictions without silently adding an arbitrary error floor."""
    out = np.where(a == 0., 1., np.inf)
    return np.divide(a, b, out=out, where=b > 0.)


def _aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    keys = ["suite", "protocol", "name"]
    metrics = ["n", "q", "d", "k", "views", "view_dim", "requested", "rmse", "mae", "r2",
               "nrmse", "matrix", "extended", "stress", "deep", "pairs", *STAGES, *EXTRAS]
    by_fold = raw.groupby(keys + ["method", "split"], sort=False)
    if raw.empty:
        raise ValueError("No scores")
    counts = by_fold.size().reset_index(name="runs")
    if (counts.runs != np.where(counts.method.isin(("full", "localized")), 1, len(SEEDS))).any():
        raise ValueError("Incomplete trial coverage")
    folds = by_fold[metrics].mean().reset_index()
    groups = folds.groupby(keys + ["method"], sort=False)
    tables = groups[metrics].mean()
    tables["folds"] = groups.size()
    tables = tables.reset_index()
    tables["long"] = tables.n >= LONG
    declared = tables.method.isin(PRIMARY)
    main = tables.loc[declared, keys + ["method", "rmse"]].copy()
    main["best"] = main.groupby(keys).rmse.transform("min")
    main["rank"] = main.groupby(keys).rmse.rank(method="average")
    main["improvability"] = np.where(main.rmse > 0, 100. * (1. - main.best / main.rmse), 0.)
    tables = tables.merge(main.drop(columns="rmse"), on=keys + ["method"], how="left", validate="1:1")
    for method in ("full", "subset"):
        fields = ["rmse", "matrix", "extended", "r2"]
        baseline = tables.loc[tables.method == method, keys + fields]
        baseline = baseline.rename(columns={f: method + "_" + f for f in fields})
        tables = tables.merge(baseline, on=keys, validate="m:1")
        a, b = tables.rmse, tables[f"{method}_rmse"]
        tables[f"vs_{method}"] = _ratio(a.to_numpy(), b.to_numpy())
        tables[f"gap_{method}"] = 100. * (a - b) / np.maximum(a, b).replace(0., 1.)
    tables["save_pct"] = 100. * (1. - tables.matrix / tables.full_matrix)
    tables["extended_save_pct"] = 100. * (1. - tables.extended / tables.full_extended)
    tables["exposure"] = "external"
    talent = tables.suite == "talent"
    tables.loc[talent, "exposure"] = "untouched"
    tables.loc[talent & tables.name.isin(TUNE), "exposure"] = "tune"
    tables.loc[talent & tables.name.isin(CHECK), "exposure"] = "check"
    return tables.sort_values(keys + ["method"]).reset_index(drop=True)


def _scopes(table: pd.DataFrame) -> Iterator[tuple[str, pd.DataFrame]]:
    yield "all", table
    for key, mask in (("long", table.long), ("short", ~table.long)):
        if mask.any():
            yield key, table[mask]
    if table.suite.iloc[0] == "talent":
        for key in ("tune", "check", "untouched"):
            if (table.exposure == key).any():
                yield key, table[table.exposure == key]
        yield "outside_tune", table[table.exposure != "tune"]


def _wins(a: np.ndarray, b: np.ndarray) -> tuple[int, int, int]:
    return int((a < b).sum()), int((a == b).sum()), int((a > b).sum())


def _gmean(values: np.ndarray) -> float:
    if (values < 0).any() or (np.isinf(values).any() and (values == 0).any()):
        return np.nan
    return float(np.exp(np.mean(np.log(values)))) if np.all(values > 0) else 0.


def _summaries(tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize raw units only within datasets. Compare normalized errors across scales."""
    summary, contrasts = [], []
    for (suite, protocol), all_tables in tables.groupby(["suite", "protocol"]):
        for scope, data in _scopes(all_tables):
            arms = {m: g.set_index("name").sort_index() for m, g in data.groupby("method")}
            ours = arms["ours"]
            n = len(ours)
            common = dict(suite=suite, protocol=protocol, scope=scope, tables=n, splits=int(ours.folds.sum()))
            rng = np.random.default_rng(seed_for("paired", suite, scope))
            draws = rng.integers(0, n, size=(DRAWS, n))
            direct = arms["subset"].gap_full.clip(lower=0.).mean()
            for method, g in arms.items():
                if not ours.index.equals(g.index):
                    raise ValueError("Unpaired comparison")
                vs = g.vs_full.to_numpy()
                win, tie, loss = _wins(g.rmse.to_numpy(), g.full_rmse.to_numpy())
                ws, ts, ls = _wins(g.rmse.to_numpy(), g.subset_rmse.to_numpy())
                summary.append(dict(
                    **common, method=method, rank=g["rank"].mean(), improvability=g.improvability.mean(),
                    median_ratio=np.median(vs), geometric_ratio=_gmean(vs), nrmse=g.nrmse.mean(), r2=g.r2.mean(),
                    excess_pct=g.gap_full.clip(lower=0.).mean(), signed_pct=g.gap_full.mean(),
                    wins=win, ties=tie, losses=loss, wins_subset=ws, ties_subset=ts, losses_subset=ls,
                    within_1pct=int((vs <= 1.01).sum()), within_5pct=int((vs <= 1.05).sum()),
                    p90_ratio=np.quantile(vs, .9), worst_ratio=vs.max(),
                    closed_pct=100. * (1. - g.gap_full.clip(lower=0.).mean() / direct) if direct else np.nan,
                    avg_save_pct=g.save_pct.mean(), total_save_pct=100. * (1. - g.matrix.sum() / g.full_matrix.sum()),
                    avg_extended_save_pct=g.extended_save_pct.mean(),
                    total_extended_save_pct=100. * (1. - g.extended.sum() / g.full_extended.sum()),
                    total_stress_save_pct=100. * (1. - g.stress.sum() / g.full_extended.sum()),
                    avg_matrix=g.matrix.mean(), matrix_sum=g.matrix.sum(), actual_views=g.views.mean(),
                    added_reader_pct=100. * (g.reader + g.write).sum() / g.full_matrix.sum(),
                ))
                if method == "ours":
                    continue
                a, b = ours.rmse.to_numpy(), g.rmse.to_numpy()
                win, tie, loss = _wins(a, b)
                # Symmetric denominator keeps near-deterministic tasks finite.
                denom = np.maximum(a, b)
                gap = 100. * (a - b) / np.where(denom > 0., denom, 1.)
                delta = (ours.r2 - g.r2).to_numpy()
                diff_ci = np.quantile(gap[draws].mean(axis=1), [.025, .975])
                r2_ci = np.quantile(delta[draws].mean(axis=1), [.025, .975])
                sign_p = binomtest(win, win + loss).pvalue if win + loss else 1.
                contrasts.append(dict(
                    **common, vs=method, wins=win, ties=tie, losses=loss, sign_p=sign_p, signed_pct=gap.mean(),
                    signed_low=diff_ci[0], signed_high=diff_ci[1], r2_delta=delta.mean(),
                    r2_low=r2_ci[0], r2_high=r2_ci[1],
                    median_ratio=np.median(_ratio(a, b)),
                ))
    return pd.DataFrame(summary), pd.DataFrame(contrasts)


def _stage_report(tables: pd.DataFrame) -> pd.DataFrame:
    fields = ["full_matrix", "matrix", "extended", "stress", *STAGES, *EXTRAS]
    main = tables[tables.method.isin(PRIMARY)]
    return main.groupby(["suite", "protocol", "method"])[fields].sum().reset_index()


def _export(folder: Path, frames: dict[str, pd.DataFrame], manifest: dict) -> None:
    folder.mkdir(exist_ok=False)
    artifacts = {}
    for tag, frame in frames.items():
        path = folder / f"{tag}.csv"
        frame.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")
        artifacts[path.name] = file_hash(path)
    with (folder / "manifest.json").open("x", encoding="utf-8") as fp:
        json.dump(dict(**manifest, artifacts=artifacts), fp, ensure_ascii=False, indent=2, allow_nan=False)
        fp.write("\n")


def main() -> None:
    from compare_rars_regression import SOURCES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Experiment containing the three quarter trials")
    parser.add_argument("--reference", help="Default: read references from --out")
    parser.add_argument("--report", default="report", help="New directory inside --out")
    parser.add_argument("--suites", nargs="+", default=list(SUITES), choices=[*SUITES, "dev", "tune", "check"])
    parser.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=PROTOCOLS)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--study", action="store_true", help="Check the auxiliary budget/selection driver")
    parser.add_argument("--check-only", action="store_true", help="Check archives without scoring")
    args = parser.parse_args()
    folder, ref = experiment(args.out), experiment(args.reference or args.out)
    target = folder / experiment(args.report).name
    if target.exists():
        raise FileExistsError("Supply a new --report directory name")
    jobs = [task for suite in args.suites for task in tasks(suite, args.repeats)]
    if len({t.key for t in jobs}) != len(jobs) or len(set(args.protocols)) != len(args.protocols):
        raise ValueError("Duplicate split or protocol")
    sources = SOURCES + (("study_rars_regression.py",) if args.study else ())
    manifest, paths = _manifest(folder, ref, jobs, args.protocols, sources)
    manifest.update(repeats=args.repeats, scorer=file_hash(Path(__file__)), check_only=args.check_only)
    frames = {"files": pd.DataFrame(paths)}
    print(json.dumps(manifest), flush=True)
    if not args.check_only:
        raw = pd.DataFrame(_records(folder, ref, jobs, args.protocols, paths))
        tables = _aggregate(raw)
        summary, pairs = _summaries(tables)
        frames.update(scores=raw, tables=tables, summary=summary, paired=pairs, stages=_stage_report(tables))
        columns = ["suite", "protocol", "method", "rank", "improvability", "median_ratio", "r2",
                   "wins", "ties", "losses", "wins_subset", "avg_save_pct", "total_save_pct"]
        print(summary.loc[(summary.scope == "all") & summary.method.isin(PRIMARY), columns].to_string(index=False))
    _export(target, frames, manifest)


if __name__ == "__main__":
    main()
