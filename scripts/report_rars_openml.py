"""Audit and score the fixed supplementary predictions on A800.

    python scripts/report_rars_openml.py --scan uj_transfer_scan \
        --pred openml_probe --out uj_transfer

An entire source, inventory, support, output and code audit precedes scoring.
Do not substitute any of these scores into the formal study.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import _rars_reg_data as reg
from _rars_reg_run import fingerprint
from audit_rars_openml import Source, sealed
from compare_selective_paper import bench
from study_rars_openml import CLASS, CODE, REAL, inputs, location, split, validate
from study_rars_reg_bank import ROOT


BOOT = 10_000
ARMS = {"clf": CLASS, "reg": REAL}
METRICS = {"clf": ("acc", "auc", "logloss"), "reg": ("rmse", "r2", "mae")}
CONTROLS = {
    "clf": (("late", "proposed"), ("prior", "write"), ("raw", "prior"), ("prior", "late"),
            ("late", "isometric"), ("isometric", "proposed"), ("write", "proposed"), ("direct", "proposed")),
    "reg": (("late", "fixed"), ("matched", "proposed"), ("late", "proposed"), ("subset", "write"),
            ("subset", "late"), ("fixed", "proposed"), ("isometric_fixed", "fixed"),
            ("isometric", "proposed"), ("late", "isometric_fixed"), ("reader", "proposed")),
}


# ---- Preflight the complete release without scoring any query
def _load(path: Path, receipt: str) -> dict:
    if reg.file_hash(path) != receipt:
        raise ValueError("File changed after sealing")
    with np.load(path, allow_pickle=False) as fp:
        if len(set(fp.files)) != len(fp.files):
            raise ValueError("Duplicate member")
        return dict(fp)


def _check_inventory(folder: Path, items: list[Source]) -> dict:
    expected = [location(folder, src, i) for src in items for i in range(src.shots)]
    if len(set(expected)) != len(expected) or set(folder.glob("*.npz")) != set(expected):
        raise ValueError("Incomplete or unexpected supplementary inventory")
    return {path.name: reg.file_hash(path) for path in expected}


def _verify(folder: Path, items: list[Source], receipts: dict, code: str) -> None:
    for src in items:
        for i in range(src.shots):
            path = location(folder, src, i)
            data = _load(path, receipts[path.name])
            batch, key, label = inputs(src, i)
            meta = validate(data, src, code, key, label)
            if src.kind == "clf":
                x, y, q = batch
                if np.unique(y).tolist() != meta["classes"] or len(x) != len(y):
                    raise ValueError("Different training classes")
            else:
                table, = batch
                y, q = table.y, table.query
            if (len(y), len(q)) != (meta["n"], meta["q"]):
                raise ValueError("Different training/validation counts")
            for draw in meta["draws"]:
                if (not draw["work"] or not all(np.isfinite(v) and v >= 0
                        for stage in draw["work"].values() for v in stage.values())):
                    raise ValueError("Missing or invalid work ledger")


# ---- Evaluate each draw independently, never ensemble prediction arrays
def _score(
    src: Source, index: int, data: dict, receipts: list, scores: list, work: list,
) -> None:
    info = json.loads(str(data["meta"]))
    if src.kind == "clf":
        _, te = split(src, index)
        labels = pd.read_parquet(src.path, columns=[reg.TARGET])[reg.TARGET].astype(str).to_numpy()
        truth, classes, all_classes = labels[te], np.array(info["classes"]), np.unique(labels)
        if src.classes != len(all_classes):
            raise ValueError(("Catalog classification size", src.name, src.classes, len(all_classes)))
        unseen = int((~np.isin(truth, classes)).sum())
    else:
        truth = reg.outcomes(src.reg_task)
        unseen = 0
    if len(truth) != info["q"]:
        raise ValueError("Wrong number of test rows")
    for draw in info["draws"]:
        trial = draw["trial"]
        label = dict(kind=src.kind, did=src.did, split=index, trial=trial)
        row = dict(label, n=info["n"], d=info["d"], q=info["q"], k=(info["n"]+3)//4, unseen=unseen)
        receipts.append(dict(label, seed=draw["seed"], support=draw["support"], evidence=draw["evidence"],
                             view=draw["view"], input=info["input"], alpha0=draw.get("alpha0", ""),
                             alpha1=draw.get("alpha1", ""), fixed=draw.get("weight", ""),
                             writes=json.dumps(draw["writes"], sort_keys=True)))
        work.append(dict(label, **{f"{section}_{name}": count for section, fields in draw["work"].items()
                                  for name, count in fields.items()}))
        for arm in ARMS[src.kind]:
            name = arm if arm == "full" else f"t{trial}_{arm}"
            prediction = data[name]
            stats = (bench.metrics(truth, classes, prediction, all_classes) if src.kind == "clf"
                     else reg.score(prediction, truth))
            row.update({f"{arm}_{k}": v for k, v in stats.items()})
            row[arm+"_matrix"] = info["full"] if arm == "full" else draw["bills"][arm]
        scores.append(row)


def _tables(frame: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    keys = ["kind", "did"]
    if frame.duplicated(keys+["split", "trial"]).any():
        raise ValueError("Repeated draw")
    for src in catalog.itertuples():
        group = frame[(frame.kind == src.kind) & (frame.did == src.did)]
        required = {(k, j) for k in range(src.splits) for j in reg.SEEDS}
        if set(zip(group.split, group.trial)) != required:
            raise ValueError("Different seed or split set")
    if len(frame) != catalog.splits.sum()*len(reg.SEEDS):
        raise ValueError("Unexpected rows")
    by_split = frame.drop(columns="trial").groupby(keys+["split"]).mean()
    by_table = by_split.groupby(level=keys).mean().reset_index()
    meta = catalog[keys+["name", "classes", "splits", "strict_set", "loose_set"]]
    return meta.merge(by_table, on=keys, validate="one_to_one")


# ---- Paired estimates and full single-deployment ledgers
def _pair(frame: pd.DataFrame, metric: str, control: str, method: str, rng: np.random.Generator) -> dict:
    a, b = (frame[k+"_"+metric].to_numpy(float) for k in (control, method))
    mask = np.isfinite(a) & np.isfinite(b)
    if metric in ("rmse", "mae"):
        mask &= a > 0.
    a, b = a[mask], b[mask]
    n = len(a)
    result = dict(metric=metric, control=control, method=method, tables=n, excluded=len(frame)-n)
    if not n:
        return result
    if metric in ("rmse", "mae"):
        result.update(ratio_median=np.median(b/a), symmetric=np.mean(200*(a-b)/(a+b)))
        delta = 100*(a-b)/a
    else:
        result.update(baseline=a.mean(), estimate=b.mean())
        delta = (b-a)*{"acc": 100., "logloss": -1., "auc": 1., "r2": 1.}[metric]
    lo, hi = np.quantile(delta[rng.integers(n, size=(BOOT, n))].mean(axis=1), [.025, .975])
    result.update(gain=delta.mean(), median=np.median(delta), lo=lo, hi=hi, wins=int((delta > 1.e-10).sum()),
                  losses=int((delta < -1.e-10).sum()), ties=int((abs(delta) <= 1.e-10).sum()))
    return result


def _summaries(tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(20261214)
    summary, costs = [], []
    for kind, all_items in tables.groupby("kind"):
        for subset in ("all", "strict", "loose"):
            frame = all_items if subset == "all" else all_items[all_items[subset+"_set"] == 1]
            for arm in ARMS[kind]:
                base, matrix = frame.full_matrix.sum(), frame[arm+"_matrix"].sum()
                costs.append(dict(kind=kind, subset=subset, method=arm, tables=len(frame), splits=frame.splits.sum(),
                                  full=base, matrix=matrix, saving=100*(1-matrix/base) if base else np.nan))
            pairs = [("full", arm) for arm in ARMS[kind] if arm != "full"]+list(CONTROLS[kind])
            for metric in METRICS[kind]:
                valid = frame
                if metric == "auc":
                    valid = frame[frame.classes == 2]
                if metric == "logloss":
                    valid = frame[frame.classes > 2]
                for a, b in pairs:
                    item = _pair(valid, metric, a, b, rng)
                    summary.append(dict(kind=kind, subset=subset, **item))
    return pd.DataFrame(summary), pd.DataFrame(costs)


def report(scan: Path, pred: Path, out: Path) -> None:
    """Bind every table to its predeclared overlap group before the score pass."""
    catalog, items = sealed(scan)
    code = fingerprint(CODE)
    hashes = _check_inventory(pred, items)
    _verify(pred, items, hashes, code)
    print("verified before scoring", len(hashes), flush=True)
    scores, receipts, external = [], [], []
    for src in items:
        for i in range(src.shots):
            path = location(pred, src, i)
            _score(src, i, _load(path, hashes[path.name]), receipts, scores, external)
    if hashes != _check_inventory(pred, items) or code != fingerprint(CODE):
        raise ValueError("Predictions changed during the analysis")
    sealed(scan)
    draws = pd.DataFrame(scores)
    tables = _tables(draws, catalog)
    summary, costs = _summaries(tables)
    files = {"draws": draws, "tables": tables, "summary": summary, "resources": costs,
             "external": pd.DataFrame(external), "receipts": pd.DataFrame(receipts)}
    out.mkdir(exist_ok=False)
    for name, frame in files.items():
        frame.to_csv(out / (name+".csv"), index=False)
    manifest = dict(code=code, scan=reg.file_hash(scan / "sealed.json"), hashes=hashes, bootstrap=BOOT,
                    files={name: reg.file_hash(out / (name+".csv")) for name in files}, seeds=list(reg.SEEDS))
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2)+"\n")
    print("checked", len(tables), "tables", len(draws), "measurements", "unseen", draws.unseen.sum()/len(reg.SEEDS))


def main() -> None:
    """Require unique result directories under the project root."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scan", "pred", "out"):
        parser.add_argument("--"+key, required=True)
    args = parser.parse_args()
    if not all(v.isidentifier() for v in vars(args).values()):
        raise ValueError("Use named experiment folders")
    report(ROOT / args.scan, ROOT / args.pred, ROOT / args.out)


if __name__ == "__main__":
    main()
