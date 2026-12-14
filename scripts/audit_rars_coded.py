"""Fixed-order diagnostic rerun for all 12 coded tables, independent of accuracy.

    python scripts/audit_rars_coded.py main --watch 9000
    python scripts/audit_rars_coded.py access --watch 15000

Use a fresh isolated tmux process for each parent. Preserve the original scores,
the immutable likelihood and all raw logits. Check both the original numerical
drift and bitwise equality of two different fixed-order implementations.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from torch import Tensor

import audit_rars_interventions as iv
from _rars_value_fixed import fixed_codes
from _rars_value_predict import _validate, predict
from _rars_value_write import encoded, open_heads
from compare_selective_paper import _bounded, bench
from study_rars_value import BASE, load_split, manifest, restricted

OUT = BASE / "fixed"
IDENTITY = ("raw_hash", "code", "assigned", "folds", "k", "seed", "trial", "original_ids", "neural")


# ---- Inspect agreement in numerical values separately from the response
def _differences(x: Tensor, other: Tensor) -> dict:
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite logit")
    y = other.cuda()
    p, q = x.softmax(1), y.softmax(1)
    return dict(exact=torch.equal(x, y), max_logit=float((x - y).abs().max()),
                max_prob=float((p - q).abs().max()), changed=int((x.argmax(1) != y.argmax(1)).sum()))


def _metrics(scores: dict, truth, classes) -> dict:
    result = {}
    for name, x in scores.items():
        prob = x.softmax(1).cpu().numpy()
        result[name] = {k: float(v) for k, v in bench.metrics(truth, classes, prob, classes).items()}
    return result


def _audit(
    meta: dict, old: list, labels: Tensor, data: dict, orig: dict, parent: str,
) -> tuple[dict, dict, dict, dict]:
    """Do not pass test labels. Call the locked comparator and the separate replay."""
    ids, order = _validate(data, labels, meta)
    native = encoded(old, labels, meta["c"])
    scores, record = predict(parent, native, old, labels, data, meta)
    what = {k: record[k] for k in IDENTITY}
    if any(what[k] != orig[k] for k in what):
        raise ValueError("Changed context, seed or neural cost")
    heads = open_heads(native, ids)
    if parent == "main":
        diag, checks = iv.probe(heads, data, orig, labels, ids, order)
        alias = {k: k for k in ("late", "proposed", "common", "factor")}
        fields = ((record[k], orig[k]) for k in ("both", "cat"))
    else:
        diag, checks = iv.cross(heads, data, orig, labels, ids, order)
        alias = {w + "_" + o: o + "_" + k for o in iv.LEVELS for w, k in (("off", "late"), (o, "proposed"))}
        fields = ((record["scopes"][k], orig["scopes"][k]) for k in iv.LEVELS)
    for new, source in fields:
        if any(new[k] != source[k] for k in ("prior", "evidence", "output", "weight")):
            raise ValueError("Changed shallow likelihood, late score or prior")
        for key, cost in new["write"].items():
            if cost["matmul"] != source["write"][key]["matmul"]:
                raise ValueError("Fixed class reductions changed matrix costs")
    for name, target in alias.items():
        if not torch.equal(diag[name], scores[target]):
            raise RuntimeError(("Fixed-order repeat disagrees", meta["idx"], name))
    archived = BASE / "logits" / parent / f"{meta['idx']}_{orig['trial']}.pt"
    original = torch.load(archived, weights_only=True, map_location="cpu")
    drift = {k: _differences(x, original[k]) for k, x in scores.items() if k in original}
    for name in ("raw", "prior", "direct"):
        if name in drift and not drift[name]["exact"]:
            raise RuntimeError(("Changed precursors", name))
    return scores, diag, dict(**what, checks=checks, drift=drift, matched=len(alias)), alias


def replay(idx: int, task: dict, split: int, parent: str, saved: str) -> dict:
    """Replay every coded arm. Attach outcomes only after checking predictor identity."""
    meta, old, labels, classes, truth = load_split(idx, task, split)
    source = torch.load(BASE / parent / f"{idx}.pt", weights_only=True, map_location="cpu")
    report = json.loads((BASE / saved / f"{idx}.json").read_text())
    if meta != report["meta"] or meta != source["meta"] or len(classes) <= 10:
        raise ValueError("Expected the same coded task")
    rows = []
    for orig, data in zip(report["rows"], source["rows"], strict=True):
        with restricted(meta["n"] * meta["c"] >= 1_000_000):
            scores, diag, facts, alias = _audit(meta, old, labels, data, orig, parent)
        measured = _metrics(scores, truth, classes)
        values = _metrics(diag, truth, classes)
        if not all(values[k] == measured[v] for k, v in alias.items()):
            raise ValueError("Inconsistent score after exact replay")
        change = {k: {metric: val - orig["metrics"][k][metric] for metric, val in item.items()}
                  for k, item in measured.items()}
        rows.append(dict(**facts, metrics=values, official=measured, difference=change))
        print("fixed", meta["dataset"], orig["trial"], facts["matched"],
              max(f["max_prob"] for f in facts["drift"].values()),
              sum(f["changed"] for f in facts["drift"].values()), flush=True)
        del scores, diag
    return dict(meta=meta, rows=rows)


# ---- Use all coded tasks, including any which happened to agree on previous hardware
def coded(root: Path = BASE) -> list[int]:
    """Select exclusively from training vocabulary size."""
    ids = [i for i in range(1340) if json.loads((root / "original" / f"{i}.json").read_text())["c"] > 10]
    if len(ids) != 12:
        raise ValueError("Unexpected coded panel")
    return ids


@torch.no_grad()
def main() -> None:
    """Never overwrite any primary score. Resume by skipping previous successful replays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", choices=("main", "access"))
    parser.add_argument("--watch", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    queue, jobs = coded(), manifest()
    root = OUT / args.parent
    saved = "predict" if args.parent == "main" else "ratios"
    root.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with _bounded(), fixed_codes(iv):
        while queue:
            pending = []
            for idx in queue:
                path = root / f"{idx}.json"
                if path.exists():
                    continue
                if not (BASE / saved / f"{idx}.json").exists():
                    pending.append(idx)
                    continue
                temp = root / f".{idx}.{os.getpid()}.partial"
                result = replay(idx, *jobs[idx], args.parent, saved)
                temp.write_text(json.dumps(result, allow_nan=False))
                os.link(temp, path)
                temp.unlink()
                torch.cuda.empty_cache()
                start = time.time()
            queue = pending
            if not queue or time.time() - start >= args.watch:
                break
            time.sleep(12)


if __name__ == "__main__":
    main()
