"""Validate and summarize frozen RARS runs on the A800 server.

    python scripts/report_rars_joint.py --run results/confirm --out results/report
    python scripts/report_rars_joint.py --dev ../results/inner1 ../results/inner2 \
        ../results/sampling results/entry results/mix --out results/internal

All method scores are means of metrics, never averages of seed probabilities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ---- Reference data and per-draw accounting
REFERENCE = Path("/data/yzk/tabicl/results/selective/paper_clf346/selective_paper_splits.csv")
KEYS = ["suite", "dataset", "split", "row_key", "n", "q", "c"]
ARMS = ("raw", "corrected", "sparse_only", "joint_only", "late", "marginal", "proposed")
METRICS = ("acc", "auc", "logloss")
OLD = ("full", "subset", "ours")
COST = ("neural", "selection", "matrix", "reader", "write", "solve", "other_solve", "trees", "routes")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _draws(path: Path, dev: bool = False) -> pd.DataFrame:
    entries = []
    parts = sorted(path.glob("part_*.jsonl"))
    if not parts or any(not (path / (p.stem[5:] + ".ok")).is_file() for p in parts):
        raise ValueError(f"Incomplete job in {path}")
    for part in parts:
        for line in part.read_text().splitlines():
            group = json.loads(line)
            if "error" in group:
                raise ValueError(group)
            draws = group.pop("rows")
            expected = [17] if dev and path.name not in ("sampling", "kernel") else [17, 71, 209]
            if [r["seed"] for r in draws] != expected:
                raise ValueError(group)
            for row in draws:
                if row["k"] != (group["n"] + 3) // 4:
                    raise ValueError("Invalid K")
                if dev and "matrix" in row:
                    row.setdefault("solve", 0)  # Counter drops entries with zero solves.
                metrics = row.pop("metrics")
                if not dev:
                    if set(metrics) != set(ARMS) or len(row["assigned"]) != 64 or len(row["base"]) != 64:
                        raise ValueError("Missing arm or assignment")
                    for key in COST:
                        row.setdefault(key, 0)
                    if any(row[k] <= 0 for k in ("neural", "selection", "matrix", "reader", "write", "trees")):
                        raise ValueError("Missing cost")
                    for arm in ARMS:
                        m = metrics[arm]
                        if set(m) != set(METRICS) or not (0 <= m["acc"] <= 1 and 0 <= m["auc"] <= 1
                                                         and m["logloss"] >= 0):
                            raise ValueError(m)
                    if any(not 0 <= x <= 3 for x in row["weights"]):
                        raise ValueError("Invalid calibration powers")
                    row["weights"] = json.dumps(row["weights"], separators=(",", ":"))
                values = {f"{arm}_{k}": v for arm, scores in metrics.items() for k, v in scores.items()}
                entries.append({**group, **row, **values})
    df = pd.DataFrame(entries).sort_values(KEYS + ["seed"])
    if df.duplicated(["suite", "dataset", "split", "seed"]).any():
        raise ValueError("Repeated trial")
    if not np.isfinite(df.select_dtypes("number")).all().all():
        raise ValueError("Non-finite result")
    return df


def _paired(draws: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    if len(draws) != 4020 or len(ref) != 1340 or ref.row_key.duplicated().any():
        raise ValueError("Expected 1,340 splits and 4,020 draws")
    for suite, n_tables, splits in [("tabarena", 38, {f"r{i}f{j}" for i in range(10) for j in range(3)}),
                                   ("talent", 200, {"0"})]:
        groups = ref[ref.suite == suite].groupby("dataset")
        if len(groups) != n_tables or any(set(g.split) != splits or len(g) != len(splits) for _, g in groups):
            raise ValueError("Incorrect reference coverage")
    check = draws.merge(ref[KEYS + ["subset_neural"]], on=KEYS, how="outer", validate="m:1", indicator=True)
    if not (check._merge == "both").all() or not (check.neural == check.subset_neural).all():
        raise ValueError("Original assignment, vocabulary, split or neural cost mismatch")
    splits = draws.drop(columns="seed").groupby(KEYS).mean(numeric_only=True).reset_index()
    s = ref.drop(columns=[k for k in ref if k.startswith("localized_")]).merge(splits, on=KEYS, validate="1:1")
    base = s.selection + s.neural
    shared = base + s.reader
    s["raw_flops"] = s["corrected_flops"] = base
    s["sparse_only_flops"] = shared + s.write
    s["joint_only_flops"] = s.selection + s.matrix
    s["late_flops"] = shared + s.matrix
    s["marginal_flops"] = s["proposed_flops"] = s.late_flops + s.write
    s["inclusive_flops"] = s.proposed_flops + s.solve + s.other_solve
    if not (s.subset_k == s.k).all() or len(s) != 1340:
        raise ValueError("Inconsistent K or split count")
    return s.sort_values(KEYS)


# ---- Average seeds, then splits, then equal-weight tables
def _bands(s: pd.DataFrame) -> dict:
    return {"all": s.n > 0, "binary": s.c == 2, "multi": s.c > 2, "native_multi": s.c.between(3, 10),
            "native": s.c <= 10, "coded": s.c > 10, "small": s.n <= 1500,
            "medium": (s.n > 1500) & (s.n < 16384), "short": s.n < 16384,
            "long": s.n >= 16384, "long_native": (s.n >= 16384) & (s.c <= 10)}


def _summary(tables: pd.DataFrame) -> pd.DataFrame:
    results = []
    rng = np.random.default_rng(20261213)
    for suite, ds in tables.groupby("suite"):
        for band, mask in _bands(ds).items():
            s = ds[mask]
            if not len(s):
                continue
            boot = rng.integers(len(s), size=(20000, len(s)))
            for arm in OLD + ARMS:
                f = s[arm + "_flops"]
                a = s[arm + "_acc"]
                diff = 100 * (a - s.full_acc)
                old = 100 * (a - s.ours_acc)
                main = np.where(s.suite == "talent", a - s.full_acc,
                                np.where(s.c == 2, s[arm + "_auc"] - s.full_auc,
                                         s.full_logloss - s[arm + "_logloss"]))
                ci = np.quantile(diff.to_numpy()[boot].mean(1), [.025, .975])
                old_ci = np.quantile(old.to_numpy()[boot].mean(1), [.025, .975])
                stats = {m: s[f"{arm}_{m}"].mean() for m in METRICS}
                results.append(dict(suite=suite, band=band, arm=arm, tables=len(s), **stats,
                                    delta_pp=diff.mean(), low=ci[0], high=ci[1], median_pp=diff.median(),
                                    min_pp=diff.min(), loss_gt_half=int((diff < -.5).sum()),
                                    vs_old_pp=old.mean(), old_low=old_ci[0], old_high=old_ci[1],
                                    acc_wins=int((diff > 1.e-10).sum()), acc_losses=int((diff < -1.e-10).sum()),
                                    primary_wins=int((main > 1.e-12).sum()), primary_losses=int((main < -1.e-12).sum()),
                                    mean_flops=f.mean(), mean_save=100 * (1 - (f / s.full_flops).mean()),
                                    total_save=100 * (1 - f.sum() / s.full_flops.sum())))
    return pd.DataFrame(results)


def _development(paths: list[Path], out: Path) -> None:
    rows = []
    for path in paths:
        data = _draws(path, dev=True)
        if set(data.split) != {"inner"} or (path.name != "entry" and data.dataset.groupby(data.suite).nunique().sum() != 238):
            raise ValueError(path)
        data.to_csv(out / f"{path.name}.csv", index=False)
        tables = data.groupby(KEYS).mean(numeric_only=True).reset_index()
        for suite, sub in [("pooled", tables), *tables.groupby("suite")]:
            for band, mask in _bands(sub).items():
                s = sub[mask]
                if len(s):
                    for col in (k for k in s if k.endswith("_acc")):
                        rows.append(dict(run=path.name, suite=suite, band=band, tables=len(s), arm=col[:-4],
                                         acc=s[col].mean(), logloss=s[col[:-4] + "_logloss"].mean()))
    pd.DataFrame(rows).to_csv(out / "development.csv", index=False)


def main() -> None:
    """Validate per-split results before reporting any aggregate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--dev", type=Path, nargs="+")
    args = parser.parse_args()
    args.out.mkdir()
    if args.dev:
        _development(args.dev, args.out)
        return
    draws = _draws(args.run)
    splits = _paired(draws, pd.read_csv(args.reference))
    tables = splits.groupby(["suite", "dataset"]).mean(numeric_only=True)
    tables["splits"] = splits.groupby(["suite", "dataset"]).size()
    tables = tables.reset_index()
    tables["delta_pp"] = 100 * (tables.proposed_acc - tables.full_acc)
    tables["vs_old_pp"] = 100 * (tables.proposed_acc - tables.ours_acc)
    tables["save_pct"] = 100 * (1 - tables.proposed_flops / tables.full_flops)
    tables["basis"] = np.where(tables.suite == "talent", "acc", np.where(tables.c == 2, "auc", "logloss"))
    summary = _summary(tables)
    for name, frame in (("draws", draws), ("splits", splits), ("tables", tables), ("summary", summary)):
        frame.to_csv(args.out / f"{name}.csv", index=False, float_format="%.15g")
    files = [args.reference, args.run / "hashes", *sorted(args.run.glob("part_*.jsonl"))]
    (args.out / "inputs.sha256").write_text("".join(f"{_digest(p)}  {p.name}\n" for p in files))
    print(summary.query("band == 'all' and arm == 'proposed'").to_string(index=False))


if __name__ == "__main__":
    main()
