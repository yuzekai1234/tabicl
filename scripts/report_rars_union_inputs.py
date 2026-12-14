"""Paired comparison with the locked same-forecast and full-field input controls.

    python scripts/report_rars_union_inputs.py --task classification --out uj_columns
    python scripts/report_rars_union_inputs.py --task regression --out uj_regcolumns
    python scripts/report_rars_union_inputs.py --task classification --preflight

Use only after the corresponding primary reports exist. Input treatment widths,
all frozen endpoints and direct reader signatures are checked prior to summaries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_append_inputs import CATEGORY, COMMON, ZEROS, matched
from _rars_reg_data import CHECKSUM, SEEDS, file_hash, outcomes, score, tasks
from _rars_reg_run import destination, fingerprint, read_result
from _rars_value_ledger import METRICS, _values
from predict_rars_continuous import digest
from study_rars_reg_bank import ROOT
import study_rars_reg_union_inputs as cont
import study_rars_union_inputs as cat


# ---- One-to-one original draw identity
UNIT = ["suite", "protocol", "name"]
KEYS = UNIT + ["split"]
CLASS_SAVED = ("full", *cat.CORE)
REAL_SAVED = ("full", "subset", "write", "late", "fixed", "matched", "proposed")
MAIN = {"single": "uj_single", "paper": "uj_paper"}


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"split": str, "trial": str, "part": str}, float_precision="round_trip")


def _classes(preflight: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref = _read(cat.PRIMARY / "report" / "draws.csv").set_index(["idx", "trial"], verify_integrity=True)
    if len(ref) != 4020:
        raise ValueError("Primary draw count")
    code = fingerprint(cat.FILES)
    rows, ids = [], []
    for idx in range(1340):
        path = cat.OUT / f"{idx}.json"
        if preflight and not path.is_file():
            continue
        batch = json.loads(path.read_text())
        sha = file_hash(path)
        if batch["main_sha"] != file_hash(cat.PRIMARY / path.name) or batch["code_sha"] != code:
            raise ValueError(("Supplement or parent identity", idx))
        for row, trial in zip(batch["rows"], SEEDS, strict=True):
            parent = ref.loc[(idx, str(trial))]
            if (row["trial"] != trial or row["k"] != (parent.n+3)//4 or row["field"] != parent.evidence_hash
                    or row["weight"] != .60 or row["output"] != parent.direct_score_hash
                    or any(row[k] != parent[k] for k in cat.TAGS if k != "trial")
                    or parent.dataset != batch["meta"]["dataset"]):
                raise ValueError(("Draw mismatch", idx, trial))
            got = _values(row["metrics"], cat.CORE+cat.ARMS)
            for key in cat.CORE:
                if (row["hashes"][key] != parent[key+"_score_hash"] or
                        any(got[key+"_"+m] != parent[key+"_"+m] for m in METRICS)):
                    raise ValueError(("Original arm changed", idx, key))
            c = int(parent.c)
            dims = {k: ([(5*c+2)//3, 3] if "field" in k else [c-1]) for k in CATEGORY}
            if row["extra"] != dims or set(row["hashes"]) != set(cat.CORE+cat.ARMS):
                raise ValueError("Wrong control dimensions")
            neural = row["neural_inputs"]
            matched(neural)
            shared = dict(suite=parent.suite, name=parent.dataset, protocol="single", split=parent.split,
                          trial=str(trial), n=parent.n, q=parent.q, k=parent.k, classes=c)
            for key in CLASS_SAVED + cat.ARMS:
                if key in CLASS_SAVED:
                    metric = {m: parent[key+"_"+m] for m in METRICS}
                    matrix = parent[key+"_flops"]
                else:
                    metric = {m: got[key+"_"+m] for m in METRICS}
                    channel = key.removesuffix("_only")
                    reader = parent.late_flops-parent.neural-parent.selection
                    matrix = parent.selection + neural[channel]
                    if not key.endswith("_only") or channel not in ZEROS:
                        matrix += reader
                rows.append(dict(**shared, method=key, matrix=matrix, **metric))
            ids.append(dict(**shared, idx=idx, file_sha=sha, main_sha=batch["main_sha"], code_sha=code,
                            seed=parent.seed, folds=parent.folds, support=parent.assigned, evidence=row["field"],
                            width=dims["field"][0]*3, weight=row["weight"]))
    return pd.DataFrame(rows), pd.DataFrame(ids)


def _sealed(protocol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = ROOT / MAIN[protocol]
    meta = json.loads((folder / "manifest.json").read_text())
    for name in ("draws.csv", "receipts.csv"):
        if file_hash(folder / name) != meta["artifacts"][name]:
            raise ValueError("Unverified main report")
    receipts = _read(folder / "receipts.csv").set_index([*KEYS, "part"], verify_integrity=True)
    raw = _read(folder / "draws.csv")
    return raw[raw.method.isin(REAL_SAVED)], receipts


def _regressions(preflight: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [*KEYS, "trial", "n", "q", "k", "method", "rmse", "r2", "matrix"]
    rows, ids, originals = [], [], []
    code = fingerprint(cont.FILES)
    for protocol in MAIN:
        reference, seals = _sealed(protocol)
        originals.append(reference[columns])
        jobs = [t for suite in ("tabarena", "talent") for t in tasks(suite)]
        if len(jobs) != 490:
            raise ValueError("Missing regression splits")
        for task in jobs:
            truth = None if preflight else outcomes(task)
            for trial in map(str, SEEDS):
                key = (task.suite, protocol, task.name, task.split, trial)
                seal = seals.loc[key]
                path = destination(cont.FOLDER, task, protocol, trial)
                if preflight and not path.is_file():
                    continue
                meta, pred = read_result(path)
                log = pred.diagnostics
                if (meta["main_sha"] != seal.sha256 or meta["code_sha"] != code or meta["checkpoint"] != CHECKSUM
                        or meta["support_sha"] != seal.support_sha or meta["seed"] != seal.seed
                        or meta["data_sha"] != seal.data_sha or meta["views"] != seal.views
                        or meta["part"] != trial or meta["protocol"] != protocol
                        or log["alpha0"] != seal.alpha0 or log["alpha1"] != seal.alpha1
                        or log["evidence"] != seal.evidence or meta["k"] != (meta["n"]+3)//4
                        or set(pred.means) != set(cont.ARMS)):
                    raise ValueError(("Unmatched regression controls", key))
                dims = {tag: ([11, 3] if "field" in tag else [1]) for tag in COMMON}
                if log["added"] != dims:
                    raise ValueError("Wrong append dimensions")
                matched({tag: pred.bills[tag] for tag in COMMON})
                shared = dict(suite=task.suite, protocol=protocol, name=task.name, split=task.split, trial=trial,
                              n=meta["n"], k=meta["k"], q=meta["q"])
                for method, estimate in pred.means.items():
                    charges = pred.bills[method]
                    if (digest(estimate) != meta["scores_sha"][method] or
                            charges.get("extra_forward", 0) != (log["donor"] if method.endswith("_fixed") else 0)):
                        raise ValueError(("Price or prediction changed", key, method))
                    if preflight:
                        continue
                    metrics = score(estimate, truth)
                    rows.append(dict(**shared, method=method, matrix=sum(charges.values()),
                                     rmse=metrics["rmse"], r2=metrics["r2"]))
                ids.append(dict(**shared, seed=meta["seed"], file_sha=file_hash(path), main_sha=seal.sha256,
                                code_sha=code, support=meta["support_sha"], evidence=log["evidence"],
                                views=meta["views"], width=33, alpha0=log["alpha0"], alpha1=log["alpha1"]))
    if not preflight and len(ids) != 2940:
        raise ValueError("Missing controls")
    return pd.concat([*originals, pd.DataFrame(rows)], ignore_index=True), pd.DataFrame(ids)


# ---- Average trials within a split, then splits within a table
def _aggregate(draws: pd.DataFrame, real: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    spec = ("rmse", "r2") if real else METRICS
    by = [*KEYS, "method"]
    if draws.duplicated([*by, "trial"]).any():
        raise ValueError("Duplicate draw")
    counts = draws.groupby(by, as_index=False).size()
    if (counts["size"] != np.where(real & counts.method.eq("full"), 1, 3)).any():
        raise ValueError("Missing trials")
    expected = 490*2 if real else 1340
    methods = REAL_SAVED+cont.ARMS if real else CLASS_SAVED+cat.ARMS
    if (set(draws.method) != set(methods) or len(counts) != len(methods)*expected
            or len(counts[KEYS].drop_duplicates()) != expected):
        raise ValueError("Incomplete suite")
    cols = ["n", "q", "k", "matrix", *spec] + ([] if real else ["classes"])
    if not np.isfinite(draws[cols].to_numpy()).all():
        raise ValueError("Missing score or accounting")
    splits = draws.groupby(by, as_index=False)[cols].mean()
    group = splits.groupby([*UNIT, "method"], as_index=False)
    tables = group[cols].mean()
    tables["folds"] = group.size()["size"]
    if (tables.folds != np.where(tables.suite == "tabarena", 30, 1)).any():
        raise ValueError("Missing folds")
    return splits, tables


def _comparisons(real: bool) -> list[tuple[str, str]]:
    ref = "subset" if real else "prior"
    result = [("late", "proposed"), (ref, "write")]
    if real:
        result += [("late", "fixed"), ("matched", "proposed")]
    for label in COMMON if real else CATEGORY:
        result += [("late", label), (label, "proposed"), (ref, label+"_only"), (label+"_only", "write")]
        if real:
            result += [("late", label+"_fixed"), (label+"_fixed", "fixed")]
        if label not in ZEROS:
            empty = "empty_field" if label == "field" else "empty_forecast"
            result += [(empty+s, label+s) for s in (("", "_only", "_fixed") if real else ("", "_only"))]
    return result


def _present(
    panel: pd.DataFrame, costs: pd.DataFrame, real: bool, metric: str, meta: dict, stats: list, pairs: list,
) -> None:
    """Use the complete deployment bill of each arm and a matched table bootstrap."""
    values = panel.pivot(index="name", columns="method", values=metric)
    matrix = costs.loc[values.index]
    if values.isna().any().any() or matrix.isna().any().any():
        raise ValueError("Unpaired table")
    if real and metric == "rmse" and values.min().min() <= 0.:
        raise ValueError("Exact prediction needs separate ratio handling")
    info = dict(**meta, metric=metric, tables=len(values))
    for name in values:
        raw = values[name].to_numpy()
        ratio = raw/values.full.to_numpy() if metric == "rmse" else raw
        measure = float(np.median(ratio)) if metric == "rmse" else raw.mean()
        stats.append(dict(**info, method=name, score=measure, matrix_mean=matrix[name].mean(),
                          total_save=100.*(1.-matrix[name].sum()/matrix.full.sum()),
                          average_save=100.*(1.-(matrix[name]/matrix.full).mean())))
    rng = np.random.default_rng(20261213)
    m = len(values)
    boot = rng.multinomial(m, np.full(m, 1./m), size=30000)
    contrasts = _comparisons(real)
    deltas = []
    for a, b in contrasts:
        va, vb = values[a].to_numpy(), values[b].to_numpy()
        if metric == "rmse":
            deltas.append(100.*(1.-vb/va))
        else:
            factor = {"acc": 100., "auc": 1., "logloss": -1., "r2": 1.}[metric]
            deltas.append(factor*vb-factor*va)
    bounds = np.quantile(boot @ np.array(deltas).T / m, [.025, .975], axis=0)
    for (a, b), d, (lo, hi) in zip(contrasts, deltas, bounds.T, strict=True):
        eps = 0. if real else 1.e-12
        w, l = int((d > eps).sum()), int((d < -eps).sum())
        pairs.append(dict(**info, control=a, method=b, delta=d.mean(), low=lo, high=hi, median=np.median(d),
                          wins=w, ties=len(values)-w-l, losses=l, worst=values.index[d.argmin()],
                          best=values.index[d.argmax()], worst_delta=d.min(), best_delta=d.max()))


def summarize(tables: pd.DataFrame, real: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep RMSE ratios, percentage point deltas and absolute AUC/log-loss changes distinct."""
    stats, pairs = [], []
    for (suite, protocol), frame in tables.groupby(["suite", "protocol"]):
        costs = frame.pivot(index="name", columns="method", values="matrix")
        expected = (13 if suite == "tabarena" else 100) if real else (38 if suite == "tabarena" else 200)
        if len(costs) != expected:
            raise ValueError("Missing tables")
        cuts = {"all": frame, "long": frame[frame.n >= 16384], "short": frame[frame.n < 16384]}
        if not real:
            cuts.update(coded=frame[frame.classes > 10])
        for band, group in cuts.items():
            meta = dict(suite=suite, protocol=protocol, band=band)
            if group.empty:
                continue
            if real:
                for key in ("rmse", "r2"):
                    _present(group, costs, True, key, meta, stats, pairs)
            else:
                _present(group, costs, False, "acc", meta, stats, pairs)
                if suite == "tabarena":
                    for key, sub in (("auc", group[group.classes == 2]), ("logloss", group[group.classes > 2])):
                        if len(sub):
                            _present(sub, costs, False, key, meta, stats, pairs)
    return pd.DataFrame(stats), pd.DataFrame(pairs)


def main() -> None:
    """Record every table including negative examples and equal-width zeros."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("classification", "regression"), required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out")
    mode.add_argument("--preflight", action="store_true",
                      help="Check signatures of completed trials without scoring or publishing any comparison")
    args = p.parse_args()
    real = args.task == "regression"
    if args.preflight:
        _, receipts = _regressions(True) if real else _classes(True)
        if not len(receipts) or receipts.duplicated([*KEYS, "trial"]).any():
            raise ValueError("Missing or duplicated trial receipts")
        print("checked", len(receipts), "available", args.task, "draws")
        return
    folder = ROOT / args.out
    if not args.out.isidentifier() or folder.exists():
        raise ValueError("Fresh output folder required")
    draws, receipts = _regressions() if real else _classes()
    splits, tables = _aggregate(draws, real)
    summary, paired = summarize(tables, real)
    frames = dict(draws=draws, receipts=receipts, splits=splits, tables=tables, summary=summary, paired=paired)
    folder.mkdir()
    for key, frame in frames.items():
        frame.to_csv(folder / f"{key}.csv", index=False)
    records = {path.name: file_hash(path) for path in sorted(folder.glob("*.csv"))}
    (folder / "manifest.json").write_text(json.dumps(records, indent=2)+"\n")
    print("verified", args.task, len(receipts), len(tables[UNIT].drop_duplicates()), "tables incl. protocols")


if __name__ == "__main__":
    main()
