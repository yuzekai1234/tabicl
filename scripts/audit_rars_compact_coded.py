"""Replay all 12 two-digit supplements with fixed class marginalizations.

    python scripts/audit_rars_compact_coded.py --watch 10000

No refitting of tree scores. Each non-tree measurement must reproduce its
original calibrated evidence digest before the fixed reduction is applied.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

import _rars_compact_score as study
from _rars_value_fixed import fixed_codes
from _rars_value_write import encoded
from audit_rars_coded import OUT, _differences, _metrics, coded
from compare_selective_paper import _bounded
from study_rars_compact import FOLDER, read_forest
from study_rars_value import load_split, manifest


# ---- Full paired repetition before any score is computed
def replay(idx: int, task: dict, j: int) -> dict:
    """Check class code, unmodified native prediction, charge and every stored scalar output."""
    meta, old, labels, classes, truth = load_split(idx, task, j)
    source = json.loads((FOLDER / "scores" / f"{idx}.json").read_text())
    if source["meta"] != meta or len(classes) <= 10:
        raise RuntimeError("Unexpected sensitivity panel")
    views = encoded(old, labels, len(classes))
    bank = read_forest(meta, True)
    rows = []
    for position, draw in enumerate(source["rows"]):
        trial = draw["trial"]
        args = (position, trial, meta, views, labels, bank)
        data, record = study.predict_all(*args)
        again, second = study.predict_all(*args)
        keys = ("trial", "seed", "assigned", "folds", "k", "code", "neural", "raw_hash", "selection", "trees")
        if any(draw[k] != record[k] or record[k] != second[k] for k in keys):
            raise RuntimeError("Different model or training rows")
        if not all(torch.equal(data[k], again[k]) for k in data):
            raise RuntimeError(("Different repeated arm", idx, trial))
        for arm in study.VARIANTS:
            for k in ("field", "output", "groups", "direct_weight", "auxiliary_weight"):
                if not draw[arm][k] == record[arm][k] == second[arm][k]:
                    raise RuntimeError(("Different upstream inputs", idx, trial, arm, k))
            for key, cost in record[arm]["write"].items():
                if cost["matmul"] != draw[arm]["write"][key]["matmul"]:
                    raise ValueError("Changed write cost")
        archived = torch.load(FOLDER / "logits" / f"{idx}_{trial}.pt", weights_only=True, map_location="cpu")
        drift = {k: _differences(data[k], value) for k, value in archived.items()}
        scores = _metrics(data, truth, classes)
        change = {k: {m: v - draw["metrics"][k][m] for m, v in item.items()} for k, item in scores.items()}
        rows.append(dict(**{k: record[k] for k in keys}, official=scores, difference=change,
                         drift=drift, matched=len(again)))
        print(meta["dataset"], trial, len(again), sum(v["changed"] for v in drift.values()), flush=True)
        del data, again
    return dict(meta=meta, rows=rows)


@torch.no_grad()
def main() -> None:
    """Use the same table inventory as the primary fixed-order replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ids, jobs = coded(), manifest()
    root = OUT / "compact"
    root.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with _bounded(), fixed_codes(study):
        while ids:
            rest = []
            for i in ids:
                target = root / f"{i}.json"
                if target.exists():
                    continue
                if not (FOLDER / "scores" / f"{i}.json").is_file():
                    rest.append(i)
                    continue
                data = replay(i, *jobs[i])
                temp = root / f".{i}.{os.getpid()}.partial"
                temp.write_text(json.dumps(data, allow_nan=False))
                os.link(temp, target)
                temp.unlink()
                torch.cuda.empty_cache()
                start = time.time()
            ids = rest
            if not ids or time.time() - start >= args.watch:
                break
            time.sleep(20)


if __name__ == "__main__":
    main()
