"""Official frozen RARS classification tables. Run inside the isolated deployment.

    python scripts/report_rars_value.py --out results/value/report
    python scripts/report_rars_value.py --main-only --out results/value/first

Each score averages the three draws within each split and then all splits of
one table. Confidence intervals resample paired tables, never individual rows,
seeds or dependent folds. All improvements use the higher-is-better direction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from _rars_value_ledger import AUX, EXTRA, FRONTIER, KEYS, MAIN, METRICS, SCOPES, collect, digest

ROOT = Path(__file__).resolve().parents[1]
UNIT = ["suite", "dataset"]
EPS = 1.e-12
B = 30000
WRITES = [("late", "proposed"), ("prior", "write"), ("cat_late", "cat_proposed")]
CHECKS = [("full", "proposed"), ("full", "late"), ("v2", "proposed"), ("v2", "late"),
          ("v2late", "v2"), ("raw", "proposed"), ("raw", "prior"), ("raw", "write"),
          ("prior", "late"), ("prior", "direct"), ("write", "proposed"), ("initial", "raw"),
          ("raw_legacy", "raw"), ("full", "full_sparse"), ("full_sparse", "proposed"),
          ("cat_proposed", "proposed"), ("cat_late", "late"), ("late65", "proposed"),
          ("direct", "proposed"), ("v1", "proposed"), ("full", "write")]
MECHANISM = [(x, "proposed") for x in ("common", "factor", "shuffled", "rotation", "reverse")]
MECHANISM += [("late", x) for x, _ in MECHANISM]
GRID = [(f"late{w}", f"proposed{w}") for w in FRONTIER]
INCREMENTS = [("p25", "p50"), ("p50", "p100"), ("p25", "p100")]
READOUT = [(a+"_"+k, b+"_"+k) for a, b in INCREMENTS for k in ("proposed", "late", "write", "direct", "prior")]
READOUT += [(p+"_late", p+"_proposed") for p in SCOPES] + [(p+"_prior", p+"_write") for p in SCOPES]
READOUT += [("proposed", "p100_proposed"), ("late", "p100_late")]
READOUT += [("full", p+"_proposed") for p in SCOPES] + [("raw", p+"_proposed") for p in SCOPES]


# ---- Equal table weighting and primary metrics
def reduce_draws(draws: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Follow the locked aggregation order. Keep row keys and trial certificates in draws.csv."""
    cols = [k for k in draws if k.endswith(("_acc", "_auc", "_logloss", "_flops", "_extended", "_limit"))
            or k in ("k", "d", "neural", "selection", "swaps", "change", "extended", "alpha", "linear_r2", "span_r2")]
    folds = draws.groupby(KEYS + ["idx"], as_index=False)[cols].mean()
    tables = folds.groupby(UNIT, as_index=False)[["n", "q", "c", *cols]].mean()
    tables["splits"] = folds.groupby(UNIT).size().to_numpy()
    tables["basis"] = np.where(tables.suite == "talent", "acc", np.where(tables.c == 2, "auc", "logloss"))
    tables["writeback_pp"] = 100 * (tables.proposed_acc - tables.late_acc)
    tables["vs_full_pp"] = 100 * (tables.proposed_acc - tables.full_acc)
    tables["vs_v2_pp"] = 100 * (tables.proposed_acc - tables.v2_acc)
    tables["save_pct"] = 100 * (1 - tables.proposed_flops / tables.full_flops)
    if len(tables) != 238 or not (tables.splits == np.where(tables.suite == "talent", 1, 30)).all():
        raise ValueError("Unequal split coverage")
    return folds, tables


def bands(s: pd.DataFrame) -> dict[str, pd.Series]:
    """Use the previous study's cutoffs on the mean number of training rows."""
    return dict(all=s.n > 0, binary=s.c == 2, multi=s.c > 2, native=s.c <= 10,
                native_multi=s.c.between(3, 10), coded=s.c > 10, small=s.n <= 1500,
                medium=(s.n > 1500) & (s.n < 16384), short=s.n < 16384, long=s.n >= 16384)


def _datasets(frame: pd.DataFrame, basic: bool = False):
    for suite, chunk in frame.groupby("suite"):
        for name, keep in bands(chunk).items():
            if basic and name not in ("all", "binary", "multi", "long", "coded"):
                continue
            part = chunk[keep]
            if not len(part):
                continue
            metrics = ["acc"]
            if (part.c == 2).all():
                metrics.append("auc")
            elif (part.c > 2).all():
                metrics.append("logloss")
            yield suite, name, part, metrics


def primary(part: pd.DataFrame, arm: str) -> np.ndarray:
    """Higher is better. Use only the sign across metrics that have different units."""
    return np.where(part.suite == "talent", part[arm + "_acc"],
                    np.where(part.c == 2, part[arm + "_auc"], -part[arm + "_logloss"]))


def _delta(part: pd.DataFrame, arm: str, metric: str) -> np.ndarray:
    if metric == "primary":
        return primary(part, arm)
    scale = dict(acc=100., auc=1., logloss=-1.)[metric]
    return scale * part[arm + "_" + metric].to_numpy()


def counts(x: np.ndarray) -> dict:
    """Strict improvements and losses with a numerical tie tolerance."""
    w, l = int((x > EPS).sum()), int((x < -EPS).sum())
    return dict(wins=w, ties=len(x) - w - l, losses=l)


def summary(tables: pd.DataFrame, arms: tuple) -> pd.DataFrame:
    """Report mean of ratios and ratio of sums separately."""
    records = []
    for suite, name, part, _ in _datasets(tables):
        for arm in arms:
            delta = 100 * (part[arm + "_acc"] - part.full_acc)
            diff = primary(part, arm) - primary(part, "full")
            total = part[arm + "_flops"]
            records.append(dict(suite=suite, band=name, arm=arm, tables=len(part),
                                **{key: part[arm + "_" + key].mean() for key in METRICS},
                                vs_full_pp=delta.mean(), vs_v2_pp=100*(part[arm + "_acc"]-part.v2_acc).mean(),
                                **{"acc_"+k: v for k, v in counts(delta.to_numpy()).items()},
                                **{"primary_"+k: v for k, v in counts(diff).items()},
                                mean_flops=total.mean(), total_flops=total.sum(),
                                mean_save=100*(1-(total / part.full_flops).mean()),
                                total_save=100*(1-total.sum()/part.full_flops.sum())))
    return pd.DataFrame(records)


# ---- Paired table inference, stratified descriptive analyses
def _pair_stats(diff: np.ndarray, boot: np.ndarray) -> dict:
    wt = counts(diff)
    nonzero = wt["wins"] + wt["losses"]
    p = binomtest(wt["wins"], nonzero).pvalue if nonzero else 1.
    low, high = np.quantile(diff[boot].mean(1), [.025, .975])
    loo = (diff.sum() - diff) / (len(diff) - 1) if len(diff) > 1 else diff
    return dict(delta=diff.mean(), low=low, high=high, median=np.median(diff),
                worst=diff.min(), best=diff.max(), loo_min=loo.min(), loo_max=loo.max(), sign_p=p, **wt)


def compare(tables: pd.DataFrame, pairs: list[tuple]) -> pd.DataFrame:
    """Paired two-sided sign tests are descriptive, without multiplicity corrections."""
    rng = np.random.default_rng(20261213)
    records = []
    for suite, name, part, metrics in _datasets(tables):
        m = len(part)
        boot = rng.integers(m, size=(B, m), dtype=np.int32)
        for base, arm in pairs:
            for metric in metrics:
                diff = _delta(part, arm, metric) - _delta(part, base, metric)
                item = _pair_stats(diff, boot)
                records.append(dict(suite=suite, band=name, metric=metric, tables=m, control=base, arm=arm,
                                    baseline=part[f"{base}_{metric}"].mean(), score=part[f"{arm}_{metric}"].mean(),
                                    **item, worst_table=part.dataset.iloc[diff.argmin()],
                                    best_table=part.dataset.iloc[diff.argmax()]))
            if suite == "tabarena" and len(metrics) == 1:
                d = primary(part, arm)-primary(part, base)
                records.append(dict(suite=suite, band=name, metric="primary_sign", tables=m,
                                    control=base, arm=arm, **counts(d)))
    return pd.DataFrame(records)


def increments(tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Distinguish both steps improving the same table from separate counts at each step."""
    records, individual = [], []
    for suite, name, part, metrics in _datasets(tables):
        if name == "all" and suite == "tabarena":
            metrics.append("primary")
        for metric in metrics:
            for tag in ("proposed", "late", "write", "direct", "prior"):
                a, b, c = [_delta(part, p + "_" + tag, metric) for p in SCOPES]
                d1, d2, d3 = b-a, c-b, c-a
                both = (d1 > EPS) & (d2 > EPS)
                weak = (d1 >= -EPS) & (d2 >= -EPS)
                records.append(dict(suite=suite, band=name, metric=metric, arm=tag, tables=len(part),
                                    **{prefix+k: v for prefix, d in (("first_", d1), ("next_", d2), ("total_", d3))
                                       for k, v in counts(d).items()},
                                    both=int(both.sum()), weak=int(weak.sum()),
                                    neither=int(((d1 <= EPS) & (d2 <= EPS)).sum()),
                                    both_worse=int(((d1 < -EPS) & (d2 < -EPS)).sum())))
                if name == "all" and tag == "proposed":
                    for i, dataset in enumerate(part.dataset):
                        actual = part.basis.iloc[i] if metric == "primary" else metric
                        individual.append(dict(suite=suite, dataset=dataset, metric=metric, basis=actual,
                                               first=d1[i], next=d2[i], total=d3[i],
                                               both=bool(both[i]), nondecreasing=bool(weak[i])))
    return pd.DataFrame(records), pd.DataFrame(individual)


def stability(draws: pd.DataFrame, folds: pd.DataFrame, pairs: list[tuple]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep table pairing for each trial, repetition or repeat/fold. Never inflate independent n."""
    frames = [("trial", str(i), g) for i, g in draws.groupby("trial")]
    ta = folds[folds.suite == "tabarena"]
    frames.extend(("repeat", str(i), g) for i, g in ta.groupby(ta.split.str.extract(r"r(\d+)f", expand=False)))
    frames.extend(("fold", str(i), g) for i, g in ta.groupby("split"))
    records, details = [], []
    cols = sorted({f"{k}_{m}" for pair in pairs for k in pair for m in METRICS})
    for level, key, group in frames:
        part = group.groupby(UNIT, as_index=False)[["c", "n", *cols]].mean()
        for suite, name, block, metrics in _datasets(part, basic=True):
            for metric in metrics:
                for base, method in pairs:
                    delta = _delta(block, method, metric) - _delta(block, base, metric)
                    records.append(dict(suite=suite, band=name, level=level, key=key, tables=len(block),
                                        control=base, arm=method, metric=metric, delta=delta.mean(), **counts(delta)))
                    if name == "all" and metric == "acc" or name in ("binary", "multi") and metric != "acc":
                        for data, value in zip(block.dataset, delta):
                            details.append(dict(suite=suite, dataset=data, level=level, control=base, arm=method,
                                                metric=metric, value=value))
    details = pd.DataFrame(details)
    details["win"] = details.value > EPS
    details["loss"] = details.value < -EPS
    by = [*UNIT, "level", "metric", "control", "arm"]
    persistence = details.groupby(by, as_index=False).agg(
        units=("value", "size"), wins=("win", "sum"), losses=("loss", "sum"), delta=("value", "mean"),
        worst=("value", "min"), best=("value", "max"))
    persistence["ties"] = persistence.units - persistence.wins - persistence.losses
    return pd.DataFrame(records), persistence


def resources(bills: pd.DataFrame, tables: pd.DataFrame) -> pd.DataFrame:
    """Single cold prediction, including all cross-fits. Compare against sum of per-table means."""
    fields = [k for k in bills.select_dtypes("number") if k not in ("idx", "trial")]
    units = bills.groupby([*UNIT, "variant"], as_index=False)[fields].mean()
    data = units.merge(tables[UNIT+["n", "c", "full_flops"]], on=UNIT, validate="m:1")
    records = []
    for tag, group in data.groupby("variant"):
        for suite, band, part, _ in _datasets(group):
            ref = part.full_flops.sum()
            if not np.allclose(part.selection + part.neural + part.read + part.write, part.proposed, atol=1., rtol=0):
                raise ValueError("Incorrect matrix sum")
            record = dict(suite=suite, band=band, variant=tag, tables=len(part), mean_full=part.full_flops.mean(),
                          **{k: part[k].mean() for k in fields})
            for key in ("selection", "neural", "read", "write", "solve", "eig_est", "late", "proposed", "extended"):
                record[key + "_pct"] = 100 * part[key].sum() / ref
            records.append(record)
    return pd.DataFrame(records)


# ---- Publication tables, diagnostics and manifest
def main() -> None:
    """Generate the complete result bundle only after validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=ROOT / "results" / "value")
    parser.add_argument("--history", type=Path, default=ROOT / "results" / "report")
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--fixed-codes", action="store_true", help="Use separate fixed-order replays for all C > 10")
    args = parser.parse_args()
    paired = not args.main_only
    draws, bills, stages = collect(args.root, args.history, paired)
    if args.fixed_codes:
        from _rars_value_sensitivity import attach
        phases = ("main", "access") if paired else ("main",)
        draws, drift = attach(draws, args.root, phases)
    folds, tables = reduce_draws(draws)
    if draws.filter(regex="^replay_").abs().to_numpy().max() > 1.e-10:
        raise ValueError("Check the full baseline against the original reference")
    arms = MAIN + EXTRA + (AUX if paired else ())
    pairs = WRITES + CHECKS + MECHANISM + GRID + (READOUT if paired else [])
    stable = WRITES + [("full", "proposed"), ("v2", "proposed"), ("late65", "proposed")]
    if paired:
        stable += [(a + "_proposed", b + "_proposed") for a, b in INCREMENTS]
        stable += [(p + "_late", p + "_proposed") for p in SCOPES]
    results = dict(draws=draws, bills=bills, stages=stages, splits=folds, tables=tables,
                   summary=summary(tables, arms), paired=compare(tables, pairs), resources=resources(bills, tables))
    cols = KEYS + ["idx"] + [k for k in draws if k.startswith(("review_", "replay_", "logits_full_"))]
    results["full_replay"] = draws[draws.trial == 17][cols + [f"full_{k}" for k in METRICS]]
    results["stability"], results["persistence"] = stability(draws, folds, stable)
    if paired:
        results["increments"], results["by_table"] = increments(tables)
    if args.fixed_codes:
        results["roundoff"] = drift
    args.out.mkdir(parents=True, exist_ok=False)
    for name, frame in results.items():
        frame.to_csv(args.out / f"{name}.csv", index=False)
    paths = [*sorted(args.out.glob("*.csv")), *sorted((ROOT / "scripts").glob("*rars_value*.py")),
             ROOT / "scripts" / "run_rars_value.sh", args.history / "splits.csv"]
    with (args.out / "checksums.txt").open("x") as fp:
        for path in paths:
            fp.write(f"{digest(path)}  {path}\n")
    print(draws.filter(regex="^replay_").abs().max().to_string())
    s = results["summary"]
    print(s[(s.band == "all") & s.arm.isin(["full", "v2", "raw", "prior", "write", "late", "proposed",
                                            "p25_proposed", "p50_proposed", "p100_proposed"])].to_string(index=False))


if __name__ == "__main__":
    main()
