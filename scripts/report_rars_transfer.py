"""Verify identical binary tasks, supports and trials in two independently frozen runs.

    export RARS_TALENT="$RARS_BENCH/talent/data"
    python scripts/report_rars_transfer.py --out transfer_replay --catalog catalog_replay --blind
    python scripts/report_rars_transfer.py --out transfer_replay --catalog catalog_replay

A800 only. The first pass does not read any outcome or classification score.
The second verifies existing classification archives, test set identity and
the ordered support before computing paired statistics. Never select on scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _rars_reg_data import CHECKSUM, SEEDS, TALENT, digest_ids, file_hash, inputs, outcomes, score, seed_for
from _rars_reg_review import check, verified
from _rars_reg_run import destination, experiment, fingerprint, read_result
from replay_rars_regression import mask_outcomes
from report_rars_catalog import _compare
from report_rars_regression import PRIMARY, _export
from run_rars_catalog import PAPER_DATA
from run_rars_transfer import SOURCES_TRANSFER, matched_tasks, ordered_rows


# ---- Existing classification results are a read-only comparison, never model inputs
CLASSIFICATION = Path(os.environ.get("RARS_CLASS_REPORTS", "/data/yzk/tabicl/results/selective"))
TABLES = CLASSIFICATION / "paper_clf346/selective_paper_tables.csv"
CHECK_CLASS = "8fa135d304a66ac9d4f920696494da2e65fc735cebf92b855cb973e5807a0739"


def _blind(root: Path, catalog: Path) -> tuple[dict, pd.DataFrame]:
    sealed, blind = verified(catalog / "blind", ("files", "inventory", "inputs"))
    check(sealed["out"] == catalog.name, "Invalid catalogue")
    reference = blind["files"]
    reference = reference[reference.protocol == "single"].set_index(["name", "part"])
    code = fingerprint(SOURCES_TRANSFER)
    rows = []
    for task in matched_tasks():
        with mask_outcomes(task):
            table, digest = inputs(task)
            n, q = len(table.y), len(table.query)
            high = table.y == table.y.max()
            for trial in SEEDS:
                part = str(trial)
                draw = seed_for(task.name, "0", trial)
                ids = ordered_rows(table.y, draw)
                path = destination(root, task, "single", part)
                header, pred = read_result(path)
                check(header["protocol"] == "single" and header["part"] == part and header["views"] == 1
                      and header["checkpoint"] == CHECKSUM and header["code"] == code and header["precision"] == "fp32"
                      and header["environment"] == sealed["environment"] and header["draw_seed"] == draw
                      and header["seed"] == seed_for(task.name, "test", trial) and np.array_equal(ids, pred.ids)
                      and header["data_sha"] == digest == reference.at[(task.name, part), "data_sha"]
                      and header["n"] == n and header["q"] == q, "Mismatched prediction")
                simple, written = pred.bills["subset"], pred.bills["ours"]
                check(all(written[k] == v for k, v in simple.items()), "Changed support cost")
                rows.append(dict(dataset=task.name, trial=part, n=n, q=q, k=len(ids), draw=draw, seed=header["seed"],
                                 data_sha=digest, support_sha=digest_ids(ids), high_share=high.mean(),
                                 selected_share=high[ids].mean(), file=str(path.relative_to(root)),
                                 sha256=file_hash(path)))
    frame = pd.DataFrame(rows)
    check(len(frame) == 60 and frame.file.is_unique, "Incomplete coverage")
    meta = dict(out=root.name, catalog=catalog.name, inventory=file_hash(catalog / "blind/manifest.json"),
                code=code, scorer=file_hash(Path(__file__)), checkpoint=CHECKSUM)
    return meta, frame


def _classification(names: set[str]) -> tuple[dict, dict]:
    check(file_hash(TABLES) == CHECK_CLASS, "Different classification table")
    official = pd.read_csv(TABLES, float_precision="round_trip")
    official = official[official.suite == "talent"].set_index("dataset")
    archive = {}
    hashes = {str(TABLES.relative_to(CLASSIFICATION)): CHECK_CLASS}
    for run, kind in (("paper_clf342", "ours"), ("paper_clf345", "subset")):
        for path in sorted((CLASSIFICATION / run).glob("data_*.jsonl")):
            hashes[str(path.relative_to(CLASSIFICATION))] = file_hash(path)
            for line in path.read_text().splitlines():
                item = json.loads(line)
                name = item["dataset"]
                if name not in names:
                    continue
                n, q = item["n"], item["q"]
                key = hashlib.sha256(f"talent|{name}|0|{n}|{q}".encode())
                for size in (n, q):
                    key.update(np.arange(size, dtype="<i8").tobytes())
                check(item["suite"] == "talent" and item["split"] == "0" and item["c"] == 2
                      and key.hexdigest() == item["row_key"], "Different classification split")
                for record in item["rows"]:
                    if (record["method"] == "subset") != (kind == "subset"):
                        continue
                    index = name, record["method"], record["seed"]
                    check(index not in archive, "Duplicate classification trial")
                    archive[index] = dict(**record, n=n, q=q)
    check(len(archive) == len(names) * 8, "Incomplete classification archives")
    for name in names:
        for method in PRIMARY:
            trials = (0,) if method in ("full", "localized") else SEEDS
            values = [archive[name, method, trial] for trial in trials]
            for stat in ("acc", "flops"):
                mean = np.mean([v["acc"] if stat == "acc" else v["neural"] + v["aux"] for v in values])
                check(np.isclose(mean, official.at[name, method + "_" + stat], rtol=1e-13, atol=1e-14),
                      "Inconsistent classification summary")
    return archive, hashes


# ---- Accuracies are evaluated from integer correct counts, including ties
def _correct(prediction: np.ndarray, truth: np.ndarray, levels: np.ndarray) -> int:
    check(len(levels) == 2 and levels[0] < levels[1] and np.isin(truth, levels).all(), "Invalid levels")
    check(prediction.shape == truth.shape and np.isfinite(prediction).all(), "Invalid binary prediction")
    return int(((prediction > .5 * (levels[0] + levels[1])) == (truth == levels[1])).sum())


def _existing(records: dict, row: Any, method: str) -> dict:
    trial = 0 if method in ("full", "localized") else int(row.trial)
    r = records[row.dataset, method, trial]
    check((r["n"], r["q"]) == (row.n, row.q), "Different classification sizes")
    if trial:
        check(r["assigned"] == row.support_sha and r["k"] == row.k, "Different ordered classification support")
    correct = round(r["acc"] * row.q)
    check(abs(correct - r["acc"] * row.q) < 1.e-7, "Expected integer count")
    return dict(correct=correct, matrix=r["neural"] + r["aux"])


def _score(root: Path, catalog: Path, files: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    archive, hashes = _classification(set(files.dataset))
    tasks = {t.name: t for t in matched_tasks()}
    for row in files.itertuples():
        for method in PRIMARY:
            _existing(archive, row, method)
        check(file_hash(root / row.file) == row.sha256, "Changed regression file")
    for name in tasks:
        check(file_hash(TALENT / name / "y_test.npy") == file_hash(PAPER_DATA / name / "y_test.npy"),
              "Different test labels")
    _, inventory = verified(catalog / "blind", ("files", "inventory", "inputs"))
    paths = inventory["files"]
    paths = paths[paths.protocol == "single"].set_index(["name", "part"])
    rows = []
    for name, calls in files.groupby("dataset"):
        task = tasks[name]
        table, _ = inputs(task)
        levels = np.unique(table.y)
        truth = outcomes(task)
        for row in calls.itertuples():
            obs = dict(dataset=name, trial=row.trial, n=row.n, q=row.q, k=row.k,
                       high_share=row.high_share, selected_share=row.selected_share, support_sha=row.support_sha)
            _, matched = read_result(root / row.file)
            original = {}
            for part in ("reference", row.trial):
                record = paths.loc[(name, part)]
                path = destination(catalog, task, "single", part)
                check(file_hash(path) == record.sha256 and row.data_sha == record.data_sha, "Different old input")
                original[part] = read_result(path)[1]
            for method in PRIMARY:
                ref = method in ("full", "localized")
                old = original["reference" if ref else row.trial]
                new = old if ref else matched
                for field, value in _existing(archive, row, method).items():
                    obs[f"class_{method}_{field}"] = value
                for tag, pred in (("reg", new), ("rank", old)):
                    prefix = tag + "_" + method
                    obs[prefix + "_correct"] = _correct(pred.means[method], truth, levels)
                    obs[prefix + "_rmse"] = score(pred.means[method], truth)["rmse"]
                    obs[prefix + "_matrix"] = sum(pred.bills[method].values())
            rows.append(obs)
    raw = pd.DataFrame(rows)
    return hashes, raw, _reduce(raw)


def _reduce(raw: pd.DataFrame) -> pd.DataFrame:
    check(set(map(str, raw.trial)) == set(map(str, SEEDS)), "Unexpected trial IDs")
    check(not raw.duplicated(["dataset", "trial"]).any(), "Duplicate draws")
    groups = raw.groupby("dataset")
    check((groups.size() == len(SEEDS)).all() and groups.q.nunique().eq(1).all(), "Incomplete draws")
    frame = groups.mean(numeric_only=True).drop(columns=["trial"], errors="ignore")
    for col in [key for key in frame if key.endswith("_correct")]:
        frame[col.removesuffix("_correct") + "_acc"] = groups[col].sum() / (len(SEEDS) * frame.q)
        del frame[col]
    return frame.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--blind", action="store_true")
    args = parser.parse_args()
    root, catalog = experiment(args.out), experiment(args.catalog)
    blind, target = root / "blind", root / "report"
    check(root != catalog and not target.exists() and args.blind != blind.exists(), "Use a new run, seal then score")
    meta, frame = _blind(root, catalog)
    if args.blind:
        _export(blind, dict(files=frame), meta)
        print("Sealed", len(frame), "draws")
        return
    _compare(blind, meta, dict(files=frame))
    hashes, draws, results = _score(root, catalog, frame)
    _export(target, dict(draws=draws, tables=results),
            dict(**meta, classification=hashes, source=file_hash(blind / "manifest.json")))
    for prefix in ("class", "reg", "rank"):
        change = results[prefix + "_ours_acc"] - results[prefix + "_subset_acc"]
        print(prefix, "wins", (change > 0.).sum(), "ties", (change == 0.).sum(), "mean", change.mean())


if __name__ == "__main__":
    main()
