"""Audit split identities, cross-table feature matches and restricted-query metrics.

    python scripts/audit_rars_boundaries.py scan --out results/value/boundaries
    python scripts/audit_rars_boundaries.py score --out results/value/boundaries

Use A800 after the original full reference and, for scoring, main predictions.
Never save row identifiers. The masks directory holds private per-query booleans.
The model always sees the original full unlabelled query block. Filters apply
only to the scoring population, never to the development or fitting procedure.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import torch

from compare_selective_paper import bench, scale
from replay_rars_value import inputs
from report_rars_value import B, _pair_stats
from study_rars_joint import ARENA, TALENT
from study_rars_value import BASE, fingerprint, manifest


ARMS = ("full", "raw", "prior", "write", "direct", "late", "proposed")
CHECKS = (("full", "proposed"), ("raw", "proposed"), ("late", "proposed"), ("prior", "write"))
MODES = ("strict", "loose")


# ---- No held-out labels in the scan
def signatures(frame: pd.DataFrame, loose: bool) -> tuple[tuple, list[bytes]]:
    """Hash the raw feature vector, preserving or ignoring type-specific column order."""
    kinds = tuple(bool(pd.api.types.is_numeric_dtype(t)) for t in frame.dtypes)
    num = frame.iloc[:, list(kinds)].to_numpy(dtype="<f4" if loose else "<f8", na_value=np.nan, copy=True)
    num[num == 0] = 0.
    num[np.isnan(num)] = np.nan
    if loose:
        num.sort(axis=1)
    text = frame.iloc[:, [not k for k in kinds]]
    schema = (len(kinds), sum(kinds)) if loose else kinds
    if text.shape[1] == 0:
        return schema, [hashlib.sha256(row.tobytes()).digest() for row in num]
    # JSON null is distinct from an input containing the literal string "None".
    result = []
    for row, words in zip(num, text.itertuples(index=False, name=None), strict=True):
        values = [None if pd.isna(w) else str(w) for w in words]
        if loose:
            values.sort(key=lambda z: (z is None, z))
        result.append(hashlib.sha256(row.tobytes() + json.dumps(values, ensure_ascii=False).encode()).digest())
    return schema, result


def _records() -> dict:
    meta = {}
    for i, (task, _) in enumerate(manifest()):
        raw = json.loads((BASE / "original" / f"{i}.json").read_text())
        suite, name, key = raw["suite"], raw["dataset"], raw["split"]
        if (suite, name, i) != (task["suite"], task["dataset"], raw["idx"]) or (suite, name, key) in meta:
            raise ValueError("Duplicate or different official split")
        meta[suite, name, key] = raw
    return meta


def _audit_ids(task: dict, n: int, q: int, meta: dict) -> list[dict]:
    suite, name = task["suite"], task["dataset"]
    if suite == "talent":
        splits = [("0", np.arange(n), np.arange(q))]
        dev = None
    else:
        path = scale.BENCH / "tabarena" / f"{int(task['openml'])}_{name}_splits.json"
        folds = {(s["repeat"], s["fold"]): s for s in json.loads(path.read_text())["splits"]}
        splits = []
        universe = np.arange(n + q)
        dev = np.asarray(folds[0, 0]["train"])
        for r in range(10):
            held = []
            for f in range(3):
                fold = folds[r, f]
                tr, te = map(np.asarray, (fold["train"], fold["test"]))
                if not np.array_equal(np.sort(np.concatenate([tr, te])), universe):
                    raise ValueError((name, r, f, "not complements"))
                held.append(te)
                splits.append((f"r{r}f{f}", tr, te))
            if not np.array_equal(np.sort(np.concatenate(held)), universe):
                raise ValueError((name, r, "not an exact three-fold partition"))
    out = []
    for key, tr, te in splits:
        info = meta[suite, name, key]
        if (scale._key(suite, name, key, tr, te) != info["row_key"] or
                len(tr) != info["n"] or len(te) != info["q"]):
            raise ValueError((suite, name, key, "training or query IDs changed"))
        out.append(dict(suite=suite, dataset=name, split=key, idx=info["idx"], n=len(tr), q=len(te),
                        r0f0_train_id_hits=len(np.intersect1d(dev, te)) if dev is not None else None))
    return out


def _hits(rows: list[bytes], ref: set) -> np.ndarray:
    return np.fromiter((x in ref for x in rows), dtype=bool, count=len(rows))


def scan(out: Path) -> None:
    """Compare train against query and query against query within compatible schemas."""
    tasks = manifest()[:238]
    meta = _records()
    ids, pairs, counts = [], [], []
    masks = {i: {} for i in range(238)}
    for mode in MODES:
        groups = defaultdict(list)
        for i, (task, j) in enumerate(tasks):
            x, _, q, key = inputs(task)
            suite, name = task["suite"], task["dataset"]
            if j != 0 or meta[suite, name, key]["idx"] != i or not x.columns.equals(q.columns):
                raise ValueError(("input or first split changed", suite, name, key))
            if mode == MODES[0]:
                ids.extend(_audit_ids(task, len(x), len(q), meta))
            schema, a = signatures(x, mode == "loose")
            query_schema, b = signatures(q, mode == "loose")
            if schema != query_schema:
                raise ValueError(("train/query type mismatch", suite, name))
            # The union of official query sets is the entire TabArena table.
            u = a+b if suite == "tabarena" else b
            groups[schema].append((i, suite, name, a, b, u, set(a), set(u)))
            if i % 25 == 0:
                print("scan", mode, i, len(x), len(q), flush=True)
        for tables in groups.values():
            for i, suite, name, train, first, union, own, _ in tables:
                matched = _hits(first, own)
                any_dev = matched.copy()
                any_cross, any_other = np.zeros(len(first), bool), np.zeros(len(first), bool)
                dev_union = np.zeros(len(union), bool)
                cross_union = np.zeros(len(union), bool)
                cross_query = np.zeros(len(union), bool)
                for h, s, t, _, _, _, ref, query_ref in tables:
                    dev_match = _hits(union, ref)
                    dev_union |= dev_match
                    if i == h:
                        continue
                    first_match = _hits(first, ref)
                    query_match = _hits(union, query_ref)
                    any_dev |= first_match
                    any_other |= first_match
                    if s != suite:
                        cross_union |= dev_match
                        any_cross |= first_match
                        cross_query |= query_match
                    if dev_match.any() or query_match.any():
                        pairs.append(dict(mode=mode, suite=suite, dataset=name, ref_suite=s, ref_dataset=t,
                                          query_union=len(union), query_to_dev=int(dev_match.sum()),
                                          query_to_query=int(query_match.sum()), first_to_dev=int(first_match.sum())))
                masks[i][mode] = any_dev
                counts.append(dict(mode=mode, idx=i, suite=suite, dataset=name, n=len(train), q=len(first),
                                   query_union=len(union), own_first=matched.sum(), any_first=any_dev.sum(),
                                   other_first=any_other.sum(), cross_first=any_cross.sum(),
                                   any_union=dev_union.sum(), cross_dev_union=cross_union.sum(),
                                   cross_query_union=cross_query.sum()))
    history = pd.DataFrame(ids)
    if sorted(history.idx) != list(range(1340)):
        raise ValueError("Incomplete split audit")
    folder = out / "masks"
    folder.mkdir(exist_ok=False)
    for i, data in masks.items():
        np.savez_compressed(folder / f"{i}.npz", **data)
    history.sort_values("idx").to_csv(out / "identities.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "matches.csv", index=False)
    pd.DataFrame(counts).sort_values(["mode", "idx"]).to_csv(out / "counts.csv", index=False)
    print("audited", len(history), "splits", len(pairs), "nonempty ordered pairs")

# ---- Score archived predictions only after the masks have been frozen
def _restricted(i: int, task: dict, folder: Path) -> list[dict]:
    suite, name = task["suite"], task["dataset"]
    bench.BENCH = ARENA if suite == "tabarena" else str(TALENT.parent.parent)
    cfg = argparse.Namespace(suite=suite, train_cap=0, query_cap=0, tabarena_repeats=10)
    split, _, y, _, target, tr, te = next(scale._tables(cfg, task))
    classes = np.unique(y)
    report = json.loads((BASE / "predict" / f"{i}.json").read_text())
    original = json.loads((BASE / "original" / f"{i}.json").read_text())
    key = scale._key(suite, name, split, tr, te)
    if key != report["meta"]["row_key"] or key != original["row_key"] or not np.isin(target, classes).all():
        raise ValueError(("archive mismatch", name))
    base = torch.load(BASE / "original" / f"{i}.pt", map_location="cpu", weights_only=True)
    novel = base["novel"].numpy()
    with np.load(folder / f"{i}.npz") as data:
        strict = novel & ~data["strict"]
        masks = dict(all=np.ones(len(te), bool), novel=novel, strict=strict, loose=strict & ~data["loose"])
    if sum(novel) != original["novel"] or any(m.shape != (len(te),) for m in masks.values()):
        raise ValueError("Stale mask")
    rows = []
    for draw in report["rows"]:
        trial = draw["trial"]
        cache = BASE / "logits" / "main" / f"{i}_{trial}.pt"
        saved = torch.load(cache, weights_only=True, map_location="cuda")
        if draw["raw_hash"] != fingerprint(saved["raw"]) or draw["both"]["output"] != fingerprint(saved["direct"]):
            raise ValueError("Archived logits changed")
        probs = {k: saved[k].softmax(1).cpu().numpy() for k in ARMS if k != "full"}
        probs["full"] = base["prob"].numpy()
        for label, mask in masks.items():
            values = {}
            for arm, p in probs.items():
                if mask.any():
                    metrics = bench.metrics(target[mask], classes, p[mask], classes)
                    for k, v in metrics.items():
                        values[f"{arm}_{k}"] = v
                        if label == "all":
                            expect = original["product"] if arm == "full" else draw["metrics"][arm]
                            if abs(expect[k] - v) > 1.e-10:
                                raise ValueError((i, arm, "score replay failed"))
            rows.append(dict(suite=suite, dataset=name, idx=i, c=len(classes), trial=trial, subset=label,
                             q=len(te), remaining=int(mask.sum()), **values))
    return rows


def _summarize(tables: pd.DataFrame, out: Path) -> None:
    stats = []
    rng = np.random.default_rng(20261213)
    for (subset, suite), s in tables.groupby(["subset", "suite"]):
        strata = [("all", s, "acc", 100.)]
        if suite == "tabarena":
            strata.extend([("binary", s[s.c == 2], "auc", 1.), ("multi", s[s.c > 2], "logloss", -1.)])
        for group, sample, metric, scale_factor in strata:
            valid = sample.dropna(subset=[f"{a}_{metric}" for a in ARMS])
            n = len(valid)
            boot = rng.integers(n, size=(B, n), dtype=np.int32)
            for control, arm in CHECKS:
                before, after = valid[f"{control}_{metric}"], valid[f"{arm}_{metric}"]
                gain = scale_factor * (after - before).to_numpy()
                stats.append(dict(subset=subset, suite=suite, band=group, metric=metric, tables=n,
                                  excluded=len(sample)-n, original_queries=int(sample.q.sum()),
                                  retained=int(valid.remaining.sum()), control=control, arm=arm,
                                  baseline=before.mean(), score=after.mean(), **_pair_stats(gain, boot)))
    pd.DataFrame(stats).to_csv(out / "paired.csv", index=False)


@torch.no_grad()
def score(out: Path) -> None:
    """Apply fixed masks after reading the archived predictions."""
    rows = []
    for i, (task, j) in enumerate(manifest()[:238]):
        if j != 0:
            raise ValueError("Not the first official split")
        rows.extend(_restricted(i, task, out / "masks"))
        if i % 25 == 0:
            print("score", i, flush=True)
    data = pd.DataFrame(rows)
    if len(data) != 238 * 3 * 4 or data.duplicated(["idx", "trial", "subset"]).any():
        raise ValueError("Incomplete score audit")
    keys = ["suite", "dataset", "idx", "c", "subset", "q", "remaining"]
    tables = data.drop(columns="trial").groupby(keys, as_index=False).mean()
    data.to_csv(out / "draws.csv", index=False)
    tables.to_csv(out / "tables.csv", index=False)
    _summarize(tables, out)
    print("scored", len(data), "cases")


def main() -> None:
    """Run one phase in the isolated deployment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["scan", "score"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.phase == "scan":
        scan(args.out)
    else:
        if (args.out / "paired.csv").exists():
            raise FileExistsError("Use a new output folder to repeat the audit")
        score(args.out)


if __name__ == "__main__":
    main()
