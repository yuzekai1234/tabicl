"""Derive RARS review tables from checked split reports, never raw query labels.

    python scripts/publish_rars_regression.py --help

The primary 4-way rankings are kept separate from all additional variants.
Each row below describes one method on one table unless a scope is specified.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from _rars_reg_data import SEEDS, seed_for
from _rars_reg_review import DATASET, Report, check
from report_rars_regression import CONTROLS, DRAWS, PRIMARY, STAGES, _scopes, _summaries


# ---- Supplementary family screen fixed in docs/rars_regression_supplement.md
RELATED = {
    "3D_Estimation_using_RSSI_of_WLAN_dataset_complete_1_target",
    "Bias_correction_r_2",
    "Large-scale_Wave_Energy_Farm_Perth_100",
    "Large-scale_Wave_Energy_Farm_Sydney_100",
    "bank8FM", "mv", "pole", "puma32H", "stock", "volume", "weather_izmir", "yprop_4_1",
}
WEIGHTS = {
    "global": {"mean", "ridge", "identity", "exponential", "quadratic", "additive"},
    "order": {"order", "order_pool"},
    "local": {"nearest", "near8", "affine", "weighted_affine", "weighted_broad", "weighted_fine",
              "weighted_laplace"},
    "kernel": {"gaussian1", "gaussian3", "laplace3"},
    "tree": {"boost64", "boost224", "boost768", "extra"},
}
PROXIES = ("boost_hist_proxy", "boost_read_proxy", "extra_read_bound", "extra_feature_proxy")
SHORT = ["rmse", "mae", "r2", "nrmse", "rank", "improvability"]
COST = ["matrix", "extended", "stress", "save_pct"]
COMMON = ["n", "q", "d", "folds", "long", "exposure", "requested"]


def _index(report: Report, method: str) -> pd.DataFrame:
    return report.tables[report.tables.method == method].set_index(DATASET).sort_index()


def _screen(rows: pd.DataFrame) -> pd.Series:
    return (rows.suite == "talent") & (rows.exposure == "untouched") & ~rows.name.isin(RELATED)


def screened_summaries(tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the same fixed suite estimator to the 38-table sensitivity group."""
    data = tables.loc[_screen(tables)]
    check(data.name.nunique() == 38 and data.name.nunique() + len(RELATED) == 50, "Family screen")
    summary, paired = _summaries(data)
    return tuple(f.loc[f.scope == "all"].assign(scope="screened") for f in (summary, paired))


def _public(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(columns={"name": "dataset", "folds": "splits"})


# ---- Main table, complementary mechanisms and accuracy on fresh query features
def main_table(report: Report, audit: pd.DataFrame | None = None) -> pd.DataFrame:
    """One wide row per suite, protocol and dataset, in original target units."""
    ours = _index(report, "ours")
    data = ours[COMMON].reset_index()
    data["screened"] = _screen(data)
    data = data.set_index(DATASET)
    for method in PRIMARY:
        arm = _index(report, method)
        fields = ["deep", "views", *SHORT, *COST]
        block = arm[fields].rename(columns={"deep": "k", "improvability": "gap_pct", "matrix": "flops"})
        block["neural"] = arm.col + arm.row + arm.icl + arm.decoder
        block["aux"] = arm.search + arm.reader + arm.write
        check(np.allclose(block.neural + block.aux, block.flops, rtol=1e-13), "Main cost decomposition")
        data = data.join(block.add_prefix(method + "_"), validate="1:1")
    data = data.join(ours[["vs_full", "vs_subset", "gap_full", "gap_subset"]].add_prefix("ours_"), validate="1:1")
    data = data.reset_index()
    if audit is not None:
        keys = ["suite", "name"]
        repeats = audit[keys + ["repeat_pct", "min_new"]]
        data = data.merge(repeats, on=keys, validate="m:1", how="left")
        check(data.repeat_pct.notna().all(), "Missing input audit")
    return _public(data)


def control_table(report: Report) -> pd.DataFrame:
    """Show absolute errors for the two baselines, all controls and complete RARS."""
    data = _index(report, "ours")[["n", "q", "k"]]
    for key in ("full", "subset", *CONTROLS, "ours"):
        fields = ["rmse", "r2", "matrix", "vs_full"]
        data = data.join(_index(report, key)[fields].add_prefix(key + "_"), validate="1:1")
    return _public(data.reset_index())


def unseen_table(rows: pd.DataFrame, audit: pd.DataFrame) -> pd.DataFrame:
    """Attach repeat rates to accuracy with fresh queries only, without any FLOPs columns."""
    measures = rows[rows.method == "ours"].set_index(DATASET).sort_index()
    data = measures[["n", "q", "folds"]].rename(columns={"q": "fresh_q"})
    for key in PRIMARY:
        method = rows[rows.method == key].set_index(DATASET)
        data = data.join(method[["rmse", "r2", "mae", "vs_full"]].add_prefix(key + "_"), validate="1:1")
    keys = ["suite", "name"]
    data = data.reset_index().merge(audit[keys + ["q", "new", "repeat_pct", "min_new"]], on=keys, validate="m:1")
    check(np.allclose(data.fresh_q, data.new), "Mismatch in fresh query counts")
    return _public(data.drop(columns="new"))


# ---- Same-budget controls and independently scored seeds
def budget_table(reports: dict[str, Report]) -> pd.DataFrame:
    """Give truncation and the matching RARS result for each of the four draws."""
    frames = []
    for label in ("eighth", "main", "half", "uniform"):
        report = reports[label]
        data = _index(report, "ours")[["n", "q", "k", "folds"]]
        data = data.loc[data.index.get_level_values("protocol") == "single"]
        config = report.config
        data = data.assign(experiment=label, keep_pct=100. / config["denominator"], selection=config["selection"])
        for method in ("full", "subset", "ours"):
            arm = _index(report, method)
            data = data.join(arm[["rmse", "r2", "vs_full", *COST]].add_prefix(method + "_"), validate="1:1")
        frames.append(data.reset_index())
    return _public(pd.concat(frames, ignore_index=True))


def seed_tables(report: Report) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Contrast each independent draw within a table, never pool its predictions."""
    scores = report.scores
    data = scores[scores.method.isin(["subset", "ours"])]
    # Each trial number has exactly one prediction per split in the verified input.
    by_trial = data.groupby(DATASET + ["trial", "method"]).rmse.mean().unstack("method")
    by_trial.columns.name = None
    full = _index(report, "full").rmse.rename("full")
    by_trial = by_trial.join(full, on=DATASET, validate="m:1").reset_index()
    by_trial["beats_subset"] = by_trial.ours < by_trial.subset
    by_trial["beats_full"] = by_trial.ours < by_trial.full
    by_trial["vs_full"] = _ratios(by_trial.ours, by_trial.full)
    by_trial["vs_subset"] = _ratios(by_trial.ours, by_trial.subset)
    check(set(by_trial.trial) == set(map(str, SEEDS)), "Unexpected trial labels")
    rows = []
    for (suite, protocol), part in by_trial.groupby(["suite", "protocol"]):
        both = part.groupby("name")[["beats_subset", "beats_full"]].all().sum()
        for trial, group in part.groupby("trial"):
            rows.append(dict(suite=suite, protocol=protocol, trial=trial, tables=len(group),
                             vs_full=group.vs_full.median(), vs_subset=group.vs_subset.median(),
                             wins_full=int(group.beats_full.sum()), wins_subset=int(group.beats_subset.sum()),
                             wins_all_trials_full=int(both.beats_full), wins_all_trials_subset=int(both.beats_subset)))
    return _public(by_trial), pd.DataFrame(rows)


def _ratios(numer: pd.Series, denom: pd.Series) -> np.ndarray:
    ratios = np.where(numer == 0., 1., np.inf)
    return np.divide(numer.to_numpy(), denom.to_numpy(), out=ratios, where=denom.to_numpy() > 0.)


def reader_table(reports: dict[str, Report]) -> pd.DataFrame:
    """Aggregate calibration diagnostics and both frozen substitutions per table."""
    report = reports["main"]
    scores = report.scores
    ours = scores[scores.method == "ours"].copy()
    weights = pd.DataFrame([json.loads(s) for s in ours.coefficients], index=ours.index)
    check(set(weights) == set.union(*WEIGHTS.values()), "Unexpected primary candidates")
    grouped = []
    for name, choices in WEIGHTS.items():
        key = "mass_" + name
        grouped.append(key)
        ours[key] = weights[sorted(choices)].sum(axis=1)
    check(np.allclose(ours[grouped].sum(axis=1), 1.), "Missing calibration mass")
    data = ours.groupby(DATASET)[["gain", "weight", "weight_sd", *grouped]].mean()
    data["leading_family"] = data[grouped].idxmax(axis=1).str.removeprefix("mass_")
    for label in ("main", "no_tree", "blocks"):
        reader = _index(reports[label], "ours")
        columns = ["rmse", "r2", "vs_full", *COST]
        if label == "blocks":
            columns.append("l1")
        data = data.join(reader[columns].add_prefix(label + "_"), validate="1:1")
    return _public(data.reset_index())


# ---- Complementary cost measures
def stage_table(report: Report) -> pd.DataFrame:
    """Decompose matrix charges and count ICL attention positions across actual views."""
    fields = DATASET + ["method"]
    cols = [*STAGES, "matrix", "solve", "triangular", "eigen", "extended", "stress"]
    data = report.tables[report.tables.method.isin(PRIMARY)]
    rows = data[fields + cols].copy()
    scores = report.scores[report.scores.method.isin(PRIMARY)].copy()
    scores["pairs_views"] = scores.pairs * scores.views
    # The complete draw inventory has uniform multiplicity within each method.
    pairs = scores.groupby(fields).pairs_views.mean().reset_index()
    joined = rows.merge(pairs, on=fields, validate="1:1")
    check(np.allclose(joined[list(STAGES)].sum(axis=1), joined.matrix, rtol=1e-13), "Missing stage work")
    return _public(joined)


def cost_table(reports: dict[str, Report]) -> pd.DataFrame:
    """Sum per-task workloads. Keep solves, tree-work proxies and L1 distances explicit."""
    rows = []
    for label, report in reports.items():
        if label in ("check", "dev"):
            continue
        data = report.tables[report.tables.method.isin(PRIMARY)]
        for (suite, protocol), part in data.groupby(["suite", "protocol"]):
            for scope, section in _scopes(part):
                if scope not in ("all", "long", "short"):
                    continue
                for method, arm in section.groupby("method"):
                    if label != "main" and method not in ("subset", "ours"):
                        continue
                    base = arm.full_matrix.sum()
                    proxy = float(arm[list(PROXIES)].sum().sum())
                    l1 = arm.l1.sum() if "l1" in arm else 0.
                    extended = arm.extended.sum() + l1
                    portions = {"mean_" + k + "_pct": (100. * arm[k] / arm.matrix).mean() for k in STAGES}
                    parts = {k: arm[k].sum() for k in [*STAGES, "solve", "triangular", "eigen", "scalar", "topk_items"]}
                    rows.append(dict(
                        experiment=label, suite=suite, protocol=protocol, scope=scope, method=method,
                        tables=len(arm), full_matrix=base, matrix=arm.matrix.sum(), extended=arm.extended.sum(),
                        l1=l1, tree_units=proxy, **parts, **portions,
                        matrix_save_pct=100. * (1. - arm.matrix.sum() / base),
                        with_solve_l1_save_pct=100. * (1. - extended / base),
                        tree32_save_pct=100. * (1. - (extended + 32 * proxy) / base),
                        tree256_save_pct=100. * (1. - (extended + 256 * proxy) / base),
                        tree_break_even=(base - extended) / proxy if proxy else np.nan,
                        tables_saving=int((arm.save_pct > 0).sum()), worst_save_pct=arm.save_pct.min(),
                    ))
    return pd.DataFrame(rows)


# ---- Additive changes on the R-squared scale
def mechanism_table(report: Report) -> pd.DataFrame:
    """Resolve the contribution of writing from fusion, holding the final weights fixed.

    Means of R2 differences add exactly. Bounded RMSE changes have different
    denominators across contrasts and must not be added or expressed as shares.
    """
    contrasts = (
        ("subset", "ours"), ("subset", "write_only"), ("subset", "late_only"),
        ("late_only", "matched"), ("matched", "ours"), ("late_only", "ours"),
        ("prior", "reader"), ("reader", "ours"), ("no_refit", "ours"), ("full", "ours"),
    )
    records = []
    for (suite, protocol), data in report.tables.groupby(["suite", "protocol"]):
        parts = list(_scopes(data))
        if suite == "talent":
            parts.append(("screened", data.loc[_screen(data)]))
        for scope, group in parts:
            if group.empty:
                continue
            err = group.pivot(index="name", columns="method", values="rmse")
            r2 = group.pivot(index="name", columns="method", values="r2")
            n = len(err)
            rng = np.random.default_rng(seed_for("paired", suite, scope))
            draws = rng.integers(0, n, size=(DRAWS, n))
            changes = {}
            for start, end in contrasts:
                delta = (r2[end] - r2[start]).to_numpy()
                changes[start, end] = delta.mean()
                before, after = err[start].to_numpy(), err[end].to_numpy()
                win, tie = int((after < before).sum()), int((after == before).sum())
                high = np.maximum(before, after)
                gap = 100. * (after - before) / np.where(high > 0., high, 1.)
                blo, bhi = np.quantile(gap[draws].mean(axis=1), [.025, .975])
                rlo, rhi = np.quantile(delta[draws].mean(axis=1), [.025, .975])
                leave_out = (gap.sum() - gap) / (n - 1) if n > 1 else np.array([np.nan])
                records.append(dict(suite=suite, protocol=protocol, scope=scope, tables=n, start=start, end=end,
                                    wins=win, ties=tie, losses=n-win-tie, r2_delta=delta.mean(), r2_low=rlo,
                                    r2_high=rhi, signed_pct=gap.mean(), signed_low=blo, signed_high=bhi,
                                    omit_one_min=leave_out.min(), omit_one_max=leave_out.max()))
            total = changes["subset", "ours"]
            steps = changes["subset", "late_only"] + changes["late_only", "matched"] + changes["matched", "ours"]
            check(np.isclose(total, steps, rtol=1e-12, atol=1e-12), "Non-additive R2 changes")
    return pd.DataFrame(records)


def reader_contrasts(reports: dict[str, Report]) -> pd.DataFrame:
    """Describe paired differences between main and the two reader variants."""
    rows = []
    main = _index(reports["main"], "ours")
    for label in ("no_tree", "blocks"):
        arm = _index(reports[label], "ours")
        aligned = arm[["rmse", "r2"]].join(main[["rmse", "r2"]], rsuffix="_primary", validate="1:1")
        for (suite, protocol), group in aligned.groupby(["suite", "protocol"]):
            a, b = group.rmse_primary.to_numpy(), group.rmse.to_numpy()
            denom = np.where(np.maximum(a, b) > 0., np.maximum(a, b), 1.)
            gap = 100. * (a - b) / denom
            rng = np.random.default_rng(seed_for("paired", suite, "all"))
            draws = rng.integers(0, len(a), size=(DRAWS, len(a)))
            low, high = np.quantile(gap[draws].mean(axis=1), [.025, .975])
            rows.append(dict(suite=suite, protocol=protocol, tables=len(a), vs=label, wins=int((a < b).sum()),
                             ties=int((a == b).sum()), losses=int((a > b).sum()), signed_pct=gap.mean(),
                             signed_low=low, signed_high=high, r2_delta=(group.r2_primary - group.r2).mean()))
    return pd.DataFrame(rows)

# ---- Fixed deep rows, nested access after the common label-stratified selection
def _visible_count(report: Report, pct: int) -> pd.Series:
    """Check the independent input digest, row count and both endpoint supports."""
    keys = ["suite", "protocol", "name", "split", "part"]
    files = report.files
    trials = files[files.part != "reference"].copy()
    refs = files[files.part == "reference"].set_index(keys[:-1]).support_sha
    scores = report.scores[report.scores.method == "ours"].rename(columns={"trial": "part"})
    trials = trials.merge(scores[keys + ["n", "k"]], on=keys, validate="1:1")
    check(len(trials) == len(scores), "Missing visibility records")
    check((trials.visible == (trials.n * pct + 99) // 100).all(), "Unexpected shallow budget")
    check(trials.visible_sha.str.fullmatch("[a-f0-9]{64}").all(), "Invalid visible index digest")
    folds = trials.groupby(["suite", "name", "split", "part"])
    check((folds.visible_sha.nunique() == 1).all(), "Reader access changes across views")
    if pct == 25:
        check((trials.visible == trials.k).all() and trials.visible_sha.equals(trials.support_sha),
              "Reader and deep support differ")
    elif pct == 100:
        full = trials.join(refs.rename("all_rows"), on=keys[:-1], validate="m:1")
        check(full.visible_sha.equals(full.all_rows), "Incomplete final access")
    return trials.groupby(DATASET).visible.mean()


def access_table(reports: dict[str, Report]) -> pd.DataFrame:
    """Pair the 25, 50 and 100 percent reading budgets with their common 25 percent support."""
    data = _index(reports["main"], "ours")[["n", "k", "q", "folds", "views", "long", "exposure"]]
    for label, arm in (("main", "ours"), ("full", "full"), ("subset", "subset")):
        cols = _index(reports["main"], arm)[["rmse", "r2", "matrix"]]
        data = data.join(cols.add_prefix(label + "_"), validate="1:1")
    for pct in (25, 50, 100):
        label = f"read{pct}"
        source = reports[label]
        count = _visible_count(source, pct)
        cols = _index(source, "ours")[["rmse", "r2", "vs_full", "vs_subset", *COST]]
        cols = cols.join(count, validate="1:1")
        for method in ("reader", "write_only", "late_only"):
            cols[method + "_rmse"] = _index(source, method).rmse
        check(cols.notna().all().all() and cols.index.equals(data.index), "Unmatched reading budgets")
        data = data.join(cols.add_prefix(label + "_"), validate="1:1")
    return _public(data.reset_index())


def access_contrasts(table: pd.DataFrame) -> pd.DataFrame:
    """Compare budgets with the same active rows. Negative bounded gaps favor the end arm."""
    rows = []
    comparisons = (
        ("read25", "read100"), ("read25", "read50"), ("read50", "read100"),
        ("main", "read100"), ("subset", "read25"), ("subset", "read100"),
    )
    for (suite, protocol), part in table.groupby(["suite", "protocol"]):
        part = part.sort_values("dataset")
        n = len(part)
        rng = np.random.default_rng(seed_for("paired", suite, "all"))
        indices = rng.integers(0, n, size=(DRAWS, n))
        for start, end in comparisons:
            before = part[start + "_rmse"].to_numpy()
            after = part[end + "_rmse"].to_numpy()
            delta = (part[end + "_r2"] - part[start + "_r2"]).to_numpy()
            high = np.maximum(before, after)
            gap = 100. * (after - before) / np.where(high > 0., high, 1.)
            low, upper = np.quantile(gap[indices].mean(axis=1), [.025, .975])
            rlo, rhi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
            rows.append(dict(suite=suite, protocol=protocol, start=start, end=end, tables=n,
                             wins=int((after < before).sum()), ties=int((after == before).sum()),
                             losses=int((after > before).sum()), signed_pct=gap.mean(), signed_low=low,
                             signed_high=upper, r2_delta=delta.mean(), r2_low=rlo, r2_high=rhi))
    return pd.DataFrame(rows)

# ---- Secondary metrics in the same four-way comparison
def metric_rows(tables: pd.DataFrame) -> pd.DataFrame:
    """Rank per-table RMSE, MAE and R2 in the proper direction, without pooling target units."""
    rows = []
    arms = tables[tables.method.isin(PRIMARY)]
    for (suite, protocol), part in arms.groupby(["suite", "protocol"]):
        for metric in ("rmse", "mae", "r2"):
            raw = part.pivot(index="name", columns="method", values=metric)
            check(set(raw.columns) == set(PRIMARY) and np.isfinite(raw).all().all(), "Invalid four-way metrics")
            errors = -raw if metric == "r2" else raw
            ranks = errors.rank(method="average", axis=1)
            n = len(raw)
            rng = np.random.default_rng(seed_for("paired", suite, "all"))
            indices = rng.integers(0, n, size=(DRAWS, n))
            for method in PRIMARY:
                entry = dict(suite=suite, protocol=protocol, tables=n, metric=metric, method=method,
                             avg_rank=ranks[method].mean(),
                             best_or_tied=int((errors[method] == errors.min(axis=1)).sum()))
                if metric == "r2":
                    entry["avg_r2"] = raw[method].mean()
                else:
                    entry["median_vs_full"] = np.median(_ratios(raw[method], raw.full))
                for base in ("full", "subset"):
                    a, b = errors[method], errors[base]
                    entry["wins_" + base] = int((a < b).sum())
                    entry["ties_" + base] = int((a == b).sum())
                    entry["losses_" + base] = int((a > b).sum())
                # Positive R2 differences and negative bounded error changes favor the named arm.
                change = (raw[method] - raw.full).to_numpy()
                if metric != "r2":
                    scale = np.maximum(raw[method], raw.full)
                    change = 100. * change / np.where(scale > 0., scale, 1.)
                low, high = np.quantile(change[indices].mean(axis=1), [.025, .975])
                unit = "delta_r2" if metric == "r2" else "bounded_pct"
                rows.append(dict(**entry, unit=unit, change_vs_full=change.mean(), low=low, high=high))
    return pd.DataFrame(rows)

# ---- Exploratory algebraic bound, computed from published metrics only
def _blend_bound(left: np.ndarray, right: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Upper bound on R2 of any constant convex mix. No query prediction is made."""
    # R(t) = (1-t)L + tR + t(1-t)D. At the midpoint the derivative is R-L.
    # If D <= |R-L| the best endpoint already attains the upper bound.
    inside = np.maximum(distance - np.abs(right - left), 0.)
    extra = np.divide(inside ** 2, 4. * distance, out=np.zeros_like(inside), where=distance > 0)
    return np.maximum(left, right) + extra


def blend_bounds(tables: pd.DataFrame) -> pd.DataFrame:
    """Bound mean R2 from the subset, reader and equal mix. Never select a test-set weight.

    Each table averages scores over equally many paired draws per split.
    A single constant for the suite is more restrictive than one per table.
    Neither bound is a deployable method or part of the primary ranking.
    """
    records = []
    for (suite, protocol), group in tables.groupby(["suite", "protocol"]):
        r2 = group.pivot(index="name", columns="method", values="r2").sort_index()
        left, right, ours = (r2[key].to_numpy() for key in ("subset", "reader", "ours"))
        dist = 4 * r2.blend50.to_numpy() - 2 * (left + right)
        check(np.isfinite(dist).all() and dist.min() >= -1e-10, "Invalid squared distance between predictions")
        dist = dist.clip(min=0.)
        for b in (25, 75):
            t = b / 100.
            predicted = (1 - t) * left + t * right + t * (1 - t) * dist
            check(np.allclose(predicted, r2[f"blend{b}"], rtol=1e-10, atol=1e-10), "Non-quadratic blend R2")
        rng = np.random.default_rng(seed_for("paired", suite, "all"))
        draw = rng.integers(0, len(r2), size=(DRAWS, len(r2)))
        per_table = _blend_bound(left, right, dist)
        shared = _blend_bound(left.mean(), right.mean(), dist.mean())
        check(shared <= per_table.mean() + 1e-12, "Invalid order of blend bounds")
        for mode in ("suite", "table"):
            if mode == "suite":
                bound = shared
                sampled = _blend_bound(left[draw].mean(1), right[draw].mean(1), dist[draw].mean(1))
            else:
                bound = per_table.mean()
                sampled = per_table[draw].mean(1)
            lo, hi = np.quantile(ours[draw].mean(1) - sampled, [.025, .975])
            records.append(dict(suite=suite, protocol=protocol, constant_within=mode, tables=len(r2),
                                subset=left.mean(), reader=right.mean(), equal=r2.blend50.mean(),
                                normalized_distance=dist.mean(), bound=float(bound), ours=ours.mean(),
                                r2_delta=ours.mean() - float(bound), r2_low=lo, r2_high=hi))
    return pd.DataFrame(records)

# ---- Exploratory cost comparison across view counts, with no re-selection
def view_tradeoffs(tables: pd.DataFrame) -> pd.DataFrame:
    """Compare actual workloads, always pairing the same dataset across view counts."""
    records = []
    fields = ["rmse", "matrix", "r2"]
    comparisons = (
        ("single", "full", "paper", "full"), ("single", "ours", "paper", "ours"),
        ("single", "full", "paper", "ours"), ("paper", "full", "single", "ours"),
        ("single", "full", "single", "ours"), ("paper", "full", "paper", "ours"),
    )
    for suite, group in tables.groupby("suite"):
        by_arm = {(p, m): g.set_index("name")[fields].sort_index()
                  for (p, m), g in group.groupby(["protocol", "method"]) if m in ("full", "ours")}
        for p, m, q, k in comparisons:
            before, after = by_arm[p, m], by_arm[q, k]
            check(before.index.is_unique and before.index.equals(after.index), "Unpaired view protocols")
            check((before.matrix > 0).all() and (after.matrix > 0).all(), "Missing matrix work")
            better, cheaper = after.rmse < before.rmse, after.matrix < before.matrix
            worse, pricier = after.rmse > before.rmse, after.matrix > before.matrix
            records.append(dict(
                suite=suite, tables=len(before), from_protocol=p, from_method=m, to_protocol=q, to_method=k,
                lower_rmse=int(better.sum()), lower_cost=int(cheaper.sum()), both_lower=int((better & cheaper).sum()),
                both_higher=int((worse & pricier).sum()),
                median_ratio=np.median(_ratios(after.rmse, before.rmse)),
                median_cost_ratio=(after.matrix / before.matrix).median(),
                total_cost_ratio=after.matrix.sum() / before.matrix.sum(), r2_delta=(after.r2 - before.r2).mean(),
            ))
    return pd.DataFrame(records)
