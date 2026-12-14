"""Evaluate feature overlap sensitivity of *unchanged* paired RARS predictions on A800.

    python scripts/audit_rars_unified_boundaries.py scan --out uj_boundaries
    python scripts/audit_rars_unified_boundaries.py score --out uj_boundaries

Use the same server environment and receipts as report_rars_reg_union.py.
Only the second phase may access evaluation outcomes. Keep masks server-side.
The feature-only development envelope deliberately overstates exposure.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterator
import warnings

import numpy as np
import pandas as pd
import torch

import _rars_reg_data as reg
from _rars_reg_run import destination, read_result
from audit_rars_boundaries import signatures
from compare_selective_paper import SEEDS, bench, scale
from replay_rars_value import inputs as classification
from study_rars_joint import ARENA, TALENT
from study_rars_reg_bank import ROOT
from study_rars_reg_union import FOLDER, history
from study_rars_union import CORE, ROOT as CLASS
from study_rars_value import BASE, fingerprint, manifest


PROTOCOLS = ("paper", "single")
REG_ARMS = ("full", "subset", "write", "late", "fixed", "matched", "proposed")
CLASS_ARMS = ("full", *CORE)
MODES = ("strict", "loose")
UNIT = ["protocol", "suite", "name"]
BOOT = 10_000


# ---- Scan. One copy of each feature table, with positions in first-split order
@dataclass
class Frame:
    """Private feature fingerprints and fold identities for one source."""

    kind: str
    suite: str
    name: str
    ids: dict[str, tuple[np.ndarray, np.ndarray]]
    schema: tuple
    rows: list[bytes]
    exposed: int
    index: dict[str, int]


def _map_folds(data: list[dict], n: int, q: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Require exact complements and true 3-fold partitions. Map to r0f0 order."""
    folds = {(f["repeat"], f["fold"]): f for f in data}
    if len(data) != 30 or len(folds) != 30:
        raise ValueError("Repeated or missing fold")
    first = folds[0, 0]
    if len(first["train"]) != n or len(first["test"]) != q:
        raise ValueError("Unexpected anchor split")
    positions = np.argsort(np.r_[first["train"], first["test"]])
    all_ids = np.arange(n + q)
    ids = {}
    for r in range(10):
        held = []
        for f in range(3):
            split = folds[r, f]
            tr, te = np.array(split["train"]), np.array(split["test"])
            if not np.array_equal(np.sort(np.r_[tr, te]), all_ids):
                raise ValueError("Not complements")
            held.append(te)
            ids[f"r{r}f{f}"] = positions[tr], positions[te]
        if not np.array_equal(np.sort(np.concatenate(held)), all_ids):
            raise ValueError("Query folds do not partition the table")
    return ids


def _frame(
    kind: str,
    suite: str,
    name: str,
    did: int,
    x: pd.DataFrame,
    query: pd.DataFrame,
    index: dict[str, int],
    mode: str,
) -> Frame:
    if not x.columns.equals(query.columns):
        raise ValueError("Inconsistent columns")
    schema, rows = signatures(x, mode == "loose")
    other, test = signatures(query, mode == "loose")
    if schema != other:
        raise ValueError(("Inconsistent schema", name))
    n, q = len(rows), len(test)
    exposed = n
    if suite == "tabarena":
        path = reg.BENCH / "tabarena" / f"{int(did)}_{name}_splits.json"
        ids = _map_folds(json.loads(path.read_text())["splits"], n, q)
        if kind == "reg":
            exposed = 0
    elif suite == "talent":
        ids = {"0" if kind == "cls" else "test": (np.arange(n), np.arange(n, n+q))}
    else:
        ids = {}
        exposed = n + q
    if ids.keys() != index.keys():
        raise ValueError("Missing split identity")
    return Frame(kind, suite, name, ids, schema, rows+test, exposed, index)


def _frames(mode: str) -> Iterator[Frame]:
    jobs = manifest()
    by_name = defaultdict(dict)
    for idx, (task, _) in enumerate(jobs):
        key = task["suite"], task["dataset"]
        raw = json.loads((BASE / "original" / f"{idx}.json").read_text())
        if (raw["suite"], raw["dataset"]) != key or raw["idx"] != idx or raw["split"] in by_name[key]:
            raise ValueError("Different classification inventory")
        by_name[key][raw["split"]] = idx
    for task, j in jobs:
        if j:
            continue
        suite, name = task["suite"], task["dataset"]
        x, _, query, key = classification(task)
        if key != ("r0f0" if suite == "tabarena" else "0"):
            raise ValueError("Unexpected first split")
        yield _frame("cls", suite, name, task.get("openml", 0), x, query, by_name[suite, name], mode)
    for suite in ("tabarena", "talent", "dev", "tune", "check"):
        jobs = reg.tasks(suite)
        index = defaultdict(dict)
        if suite in ("tabarena", "talent"):
            for i, task in enumerate(jobs):
                index[task.name][task.split] = i
        for task in jobs:
            if suite == "tabarena" and task.split != "r0f0":
                continue
            table, _ = reg.inputs(task)
            yield _frame("reg", suite, task.name, task.did, table.x, table.query, index[task.name], mode)


def _split_masks(frame: Frame, envelope: set[bytes]) -> Iterator[tuple[str, dict]]:
    # Compact integer codes for equality, never persist the codes or hashes.
    ids, distinct = pd.factorize(np.asarray(frame.rows, dtype=object))
    hits = np.array([value in envelope for value in distinct], bool)[ids]
    for key, (train, query) in frame.ids.items():
        seen = np.zeros(len(distinct), bool)
        seen[ids[train]] = True
        yield key, dict(own=seen[ids[query]], envelope=hits[query], id_hit=query < frame.exposed)


def _path(out: Path, kind: str, suite: str, i: int, mode: str) -> Path:
    return out / "masks" / f"{kind}_{suite}_{i}_{mode}.npz"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan(out: Path) -> None:
    """Build and seal the feature-only masks, then end the process."""
    (out / "masks").mkdir(parents=True, exist_ok=False)
    records, inventory = [], []
    for mode in MODES:
        frames = []
        exposed = defaultdict(set)
        for i, frame in enumerate(_frames(mode)):
            if i % 40 == 0:
                print(mode, i, frame.suite, flush=True)
            inventory.append(dict(mode=mode, kind=frame.kind, suite=frame.suite, name=frame.name,
                                  total=len(frame.rows), exposed=frame.exposed, splits=len(frame.ids)))
            exposed[frame.schema].update(frame.rows[:frame.exposed])
            if frame.ids:
                frames.append(frame)
        if len(frames) != 351 or i+1 != 351+86:
            raise ValueError("Inventory changed")
        for frame in frames:
            for split, masks in _split_masks(frame, exposed[frame.schema]):
                i = frame.index[split]
                path = _path(out, frame.kind, frame.suite, i, mode)
                if path.exists():
                    raise ValueError("Mask name collision")
                np.savez_compressed(path, **masks)
                records.append(dict(mode=mode, kind=frame.kind, suite=frame.suite, name=frame.name, split=split,
                                    idx=i, q=len(masks["own"]), sha256=_hash(path),
                                    **{k: int(v.sum()) for k, v in masks.items()}))
        del frames, exposed
    counts = pd.DataFrame(records)
    if len(records) != 2*1830 or counts.duplicated(["kind", "suite", "name", "split", "mode"]).any():
        raise ValueError("Mask grid incomplete")
    pd.DataFrame(inventory).to_csv(out / "inventory.csv", index=False)
    counts.to_csv(out / "coverage.csv", index=False)
    (out / "sealed.json").write_text(json.dumps({k: _hash(out / k) for k in ("coverage.csv", "inventory.csv")}))
    print("sealed", len(records), flush=True)


# ---- Test outcomes only after verifying the seal and corresponding boolean arrays
def _conditions(strict: dict, loose: dict, identity: bool, novel: np.ndarray | None) -> dict[str, np.ndarray]:
    if not np.array_equal(strict["id_hit"], loose["id_hit"]):
        raise ValueError("Row ordering changed")
    own = strict["own"]
    distinct = ~own & ~strict["envelope"]
    conservative = distinct & ~loose["own"] & ~loose["envelope"]
    result = dict(all=np.ones_like(own), seen=own, new=~own, strict=distinct, loose=conservative)
    if identity:
        if np.any(distinct & strict["id_hit"]):
            raise ValueError("A development ID escaped the strict mask")
        result["held_id"] = ~strict["id_hit"]
    if novel is not None:
        result.update(novel=novel, strict_novel=distinct & novel, loose_novel=conservative & novel)
    return result


def _read_masks(out: Path) -> dict:
    seal = json.loads((out / "sealed.json").read_text())
    if set(seal) != {"inventory.csv", "coverage.csv"} or any(_hash(out / k) != v for k, v in seal.items()):
        raise ValueError("Seal mismatch")
    values = defaultdict(dict)
    for row in pd.read_csv(out / "coverage.csv", dtype={"split": str}).itertuples():
        path = _path(out, row.kind, row.suite, row.idx, row.mode)
        if _hash(path) != row.sha256:
            raise ValueError("Mask changed")
        with np.load(path) as saved:
            masks = dict(saved)
        if any(v.shape != (row.q,) or v.dtype != bool or v.sum() != getattr(row, k) for k, v in masks.items()):
            raise ValueError("Different coverage")
        values[row.kind, row.suite, row.name, row.split][row.mode] = masks
    if len(values) != 1830 or any(set(item) != set(MODES) for item in values.values()):
        raise ValueError("Incomplete mask record")
    return dict(values)

def _class_values(target: np.ndarray, prob: np.ndarray, use_auc: bool) -> dict[str, float]:
    """Same indexing, minimum probability and normalization as eval_clf.metrics."""
    values = np.asarray(prob, dtype=np.float64).clip(min=1.e-15)
    values /= values.sum(axis=1, keepdims=True)
    if len(target) != len(values) or not len(target) or not np.isfinite(values).all():
        raise ValueError("Invalid classified query")
    # sklearn also clips after normalizing. This matters for zero probabilities
    # when the original (unnormalized) score sum exceeds 1e-15 / eps.
    eps = np.finfo(values.dtype).eps
    assigned = values[np.arange(len(target)), target].clip(min=eps, max=1.-eps)
    metrics = dict(acc=float(np.mean(values.argmax(1) == target)), logloss=-float(np.log(assigned).mean()))
    if use_auc:
        from sklearn.metrics import roc_auc_score

        metrics["auc"] = float(roc_auc_score(target, values[:, 1])) if np.unique(target).size == 2 else np.nan
    return metrics


def _match(observed: float, original: float) -> None:
    if not np.isclose(observed, original, atol=1.e-10, rtol=1.e-12):
        raise ValueError(("Original score not recovered", observed, original))


def _class_cases(masks: dict) -> Iterator[dict]:
    jobs = manifest()
    files = defaultdict(list)
    for idx, (task, _) in enumerate(jobs):
        files[task["suite"], task["dataset"]].append(idx)
    for task, j in jobs:
        if j:
            continue
        suite, name = task["suite"], task["dataset"]
        bench.BENCH = ARENA if suite == "tabarena" else str(TALENT.parent.parent)
        config = argparse.Namespace(suite=suite, train_cap=0, query_cap=0, tabarena_repeats=10)
        for i, data in zip(files[suite, name], scale._tables(config, task), strict=True):
            if i % 100 == 0:
                print("classification", i, flush=True)
            split, _, y, _, truth, tr, te = data
            original = json.loads((BASE / "original" / f"{i}.json").read_text())
            record = json.loads((CLASS / f"{i}.json").read_text())
            key = scale._key(suite, name, split, tr, te)
            classes = np.unique(y)
            if (original["row_key"] != key or record["meta"]["row_key"] != key
                    or original["features"] != record["meta"]["features"] or not np.isin(truth, classes).all()
                    or tuple(r["trial"] for r in record["rows"]) != tuple(SEEDS)):
                raise ValueError(("Split mismatch", i))
            full = torch.load(BASE / "original" / f"{i}.pt", map_location="cpu", weights_only=True)
            novel = full["novel"].numpy()
            if novel.sum() != original["novel"] or novel.shape != (len(te),) or novel.dtype != bool:
                raise ValueError("Stale novelty record")
            base = masks.pop(("cls", suite, name, split))
            subsets = _conditions(**base, identity=suite == "tabarena", novel=novel)
            target = np.searchsorted(classes, truth)
            for draw in record["rows"]:
                trial = draw["trial"]
                dest = CLASS / "logits" / f"{i}_{trial}.pt"
                saved = torch.load(dest, weights_only=True, map_location="cuda")
                if set(CORE) != set(saved) or any(fingerprint(x) != draw["hashes"][a] for a, x in saved.items()):
                    raise ValueError("Logit archive mismatch")
                pred = {a: v.softmax(1).cpu().numpy() for a, v in saved.items()}
                pred["full"] = full["prob"].numpy()
                expected = dict(draw["metrics"], full=original["product"])
                for subset, mask in subsets.items():
                    fields = {}
                    if mask.any():
                        for arm in CLASS_ARMS:
                            vals = _class_values(target[mask], pred[arm][mask], len(classes) == 2)
                            for k, v in vals.items():
                                if subset == "all":
                                    _match(v, expected[arm][k])
                                fields[f"{arm}_{k}"] = v
                    yield dict(protocol="classification", suite=suite, name=name, split=split, trial=trial,
                               c=len(classes), q=len(te), kept=int(mask.sum()), subset=subset, **fields)


def _reg_values(task: reg.Task, proto: str, part: str, receipt: dict, key: str) -> dict:
    path = history(task, proto, part) if part == "reference" else destination(FOLDER, task, proto, part)
    if reg.file_hash(path) != receipt["sha256"]:
        raise ValueError(("Changed regression archive", path))
    meta, pred = read_result(path)
    if meta["data_sha"] != key or receipt["data_sha"] != key or meta["support_sha"] != receipt["support_sha"]:
        raise ValueError("Changed regression features, ordering or test block")
    return pred.means


def _reg_cases(masks: dict) -> Iterator[dict]:
    registry, original = {}, {}
    for proto in PROTOCOLS:
        folder = ROOT / ("uj_"+proto)
        keys = ["suite", "name", "split", "protocol"]
        receipts = pd.read_csv(folder / "receipts.csv", dtype={"part": str})
        registry.update(receipts.set_index(keys+["part"], verify_integrity=True).to_dict(orient="index"))
        rows = pd.read_csv(folder / "draws.csv", usecols=keys+["trial", "method", "rmse"], dtype={"trial": str})
        original.update(rows.set_index(keys+["trial", "method"], verify_integrity=True).rmse.to_dict())
    if len(registry) != 2*490*4:
        raise ValueError("Missing regression receipts")
    for i, task in enumerate(reg.tasks("tabarena") + reg.tasks("talent")):
        if i % 50 == 0:
            print("regression", i, flush=True)
        base = masks.pop(("reg", task.suite, task.name, task.split))
        subsets = _conditions(**base, identity=False, novel=None)
        table, key = reg.inputs(task)
        truth = reg.outcomes(task)
        if len(table.query) != len(truth):
            raise ValueError("Changed query size")
        for proto in PROTOCOLS:
            context = task.suite, task.name, task.split, proto
            archives = {p: _reg_values(task, proto, p, registry.pop((*context, p)), key)
                        for p in ("reference", *map(str, reg.SEEDS))}
            for trial in reg.SEEDS:
                pred = {a: archives["reference" if a == "full" else str(trial)][a] for a in REG_ARMS}
                for subset, mask in subsets.items():
                    fields = {}
                    if mask.any():
                        for arm, y in pred.items():
                            v = reg.score(y[mask], truth[mask])["rmse"]
                            if subset == "all":
                                part = "reference" if arm == "full" else str(trial)
                                _match(v, original[(*context, part, arm)])
                            fields[f"{arm}_rmse"] = v
                    yield dict(protocol=proto, suite=task.suite, name=task.name, split=task.split, trial=trial,
                               c=0, q=len(truth), kept=int(mask.sum()), subset=subset, **fields)
    if registry:
        raise ValueError("Unused regression receipts")


# ---- Each table contributes one number. Missing folds and population changes stay visible
def _aggregate(draws: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = [*UNIT, "c", "subset", "split", "q", "kept"]
    if draws.duplicated(key+["trial"]).any() or not (draws.groupby(key).size() == 3).all():
        raise ValueError("Need three distinct draws per subset")
    splits = draws.drop(columns="trial").groupby(key, as_index=False).mean()
    if len(splits[splits.subset == "all"]) != 1340+2*490:
        raise ValueError("Missing original splits")
    if not (splits[splits.subset == "all"].q == splits[splits.subset == "all"].kept).all():
        raise ValueError("Unfiltered set changed")
    first = splits[(splits.suite == "tabarena") & (splits.split == "r0f0")].copy()
    if len(first[first.subset == "all"]) != 38+2*13:
        raise ValueError("First split missing")
    pooled = pd.concat([splits.assign(scope="all"), first.assign(scope="first")], ignore_index=True)
    pooled["valid"] = pooled.kept > 0
    pooled["auc_valid"] = pooled.full_auc.notna()
    pooled["auc_q"] = pooled.kept.where(pooled.auc_valid, 0)
    group = [*UNIT, "c", "scope", "subset"]
    rules = {c: "mean" for c in splits.columns if c not in key}
    rules.update(q="sum", kept="sum", valid="sum", auc_valid="sum", auc_q="sum", split="size")
    tables = pooled.groupby(group, as_index=False).agg(rules).rename(columns={"split": "splits"})
    tables["coverage"] = tables.kept / tables.q
    return splits, tables


def _paired(data: pd.DataFrame, metric: str, control: str, method: str, rng: np.random.Generator) -> dict:
    valid = data.dropna(subset=[control+"_"+metric, method+"_"+metric])
    if metric == "rmse":
        valid = valid[valid[control+"_rmse"] > 0]
    n = len(valid)
    result = dict(control=control, method=method, metric=metric, tables=n, excluded=len(data)-n,
                  original_queries=int(data.q.sum()), original_splits=int(data.splits.sum()),
                  queries=int((valid.auc_q if metric == "auc" else valid.kept).sum()),
                  splits=int((valid.auc_valid if metric == "auc" else valid.valid).sum()))
    if not n:
        return result
    a, b = (valid[x+"_"+metric].to_numpy() for x in (control, method))
    value = (b-a) * {"acc": 100, "auc": 1, "logloss": -1, "rmse": -1}[metric]
    if metric == "rmse":
        result.update(ratio_median=np.median(b/a), symmetric=(200*value/(a+b)).mean())
        value = 100*value/a
    else:
        result.update(baseline=a.mean(), estimate=b.mean())
    indices = rng.integers(n, size=(BOOT, n))
    lo, hi = np.quantile(value[indices].mean(axis=1), [.025, .975])
    result.update(gain=value.mean(), lo=lo, hi=hi, median=np.median(value),
                  wins=int((value > 1.e-10).sum()), ties=int((abs(value) <= 1.e-10).sum()),
                  losses=int((value < -1.e-10).sum()))
    return result


def _summary(tables: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(20261214)
    rows = []
    for (proto, suite, scope, subset), data in tables.groupby(["protocol", "suite", "scope", "subset"]):
        groups = [("acc", data)] if proto == "classification" else [("rmse", data)]
        pairs = [("full", "proposed"), ("late", "proposed")]
        if proto == "classification":
            pairs.extend([("prior", "write"), ("raw", "proposed"), ("prior", "late")])
            if suite == "tabarena":
                groups.extend([("auc", data[data.c == 2]), ("logloss", data[data.c > 2])])
        else:
            pairs.extend([("late", "fixed"), ("matched", "proposed"), ("subset", "write"),
                          ("subset", "proposed"), ("subset", "late")])
        for metric, valid in groups:
            for half in ([False, True] if subset == "strict" else [False]):
                sample = valid[valid.coverage >= .5] if half else valid
                for control, method in pairs:
                    result = _paired(sample, metric, control, method, rng)
                    rows.append(dict(protocol=proto, suite=suite, scope=scope, subset=subset, half=half,
                                     all_tables=len(valid), **result))
    return pd.DataFrame(rows)


def score(out: Path) -> None:
    """Verify every unfiltered score, then publish only aggregate and per-table measures."""
    if (out / "paired.csv").exists():
        raise FileExistsError("Use a fresh output")
    masks = _read_masks(out)
    records = list(_class_cases(masks))
    records.extend(_reg_cases(masks))
    if masks:
        raise ValueError("Unused masks")
    draws = pd.DataFrame(records)
    splits, tables = _aggregate(draws)
    summary = _summary(tables)
    for name, data in (("draws", draws), ("splits", splits), ("tables", tables), ("paired", summary)):
        data.to_csv(out / f"{name}.csv", index=False)
    print("verified", len(draws), len(splits), len(tables), len(summary), flush=True)


def main() -> None:
    """Run one audit phase in the private deployment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["scan", "score"])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Expected an experiment name")
    torch.set_num_threads(2)
    warnings.filterwarnings("once")
    folder = ROOT / args.out
    if args.phase == "scan":
        scan(folder)
    else:
        score(folder)


if __name__ == "__main__":
    main()
