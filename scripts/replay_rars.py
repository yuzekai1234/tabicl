"""Outcome-blind replay of the public predictor on A800. Predictions first, then archive comparison.

    python scripts/replay_rars.py collect 0 4
    python scripts/replay_rars.py compare 0 1
    python scripts/replay_rars.py collect 0 4 --recipes frame
    python scripts/replay_rars.py compare 0 1 --recipes frame
    python scripts/replay_rars.py collect 0 1 --recipes union
    python scripts/replay_rars.py compare 0 1 --recipes union

Use the geometric cases in replay_rars_value.py. TabArena target rows are masked
in memory and TALENT query label files are not opened. Never use the archived
probabilities as input. A missing archive is reported as pending.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from compare_selective_paper import bench
from predict_rars import predict_rars
from replay_rars_value import cases, inputs
from study_rars_value import BASE, fingerprint, manifest

OUT = BASE / "standalone"


# ---- Each arm is called separately, with no access to paired results
def run(i: int, task: dict, recipe: str, arm: str, dest: Path) -> None:
    """Create an unscored block for later comparison."""
    x, y, q, split = inputs(task)
    seed = bench._seed(task["dataset"], split, 17)
    print("begin", i, recipe, arm, flush=True)
    p = predict_rars(x, y, q, seed=seed, recipe=recipe, arm=arm)
    passes = 0 if arm == "direct" else (1 if len(p.classes) <= 10 else 2)
    if not np.array_equal(p.classes, np.unique(y)) or p.native_passes != passes:
        raise ValueError("Different label vocabulary or pass count")
    if len(p.indices) != (len(y)+3)//4 or (np.diff(p.indices) <= 0).any():
        raise ValueError("Wrong selected rows")
    if not np.isfinite(p.logits).all() or not np.allclose(p.probabilities.sum(1), 1.):
        raise ValueError("Invalid prediction")
    temp = dest.with_suffix(f".{os.getpid()}.partial")
    item = dict(idx=i, dataset=task["dataset"], suite=task["suite"], split=split, seed=seed, arm=arm,
                recipe=recipe, assigned=fingerprint(torch.as_tensor(p.indices)), passes=p.native_passes,
                logits=torch.as_tensor(p.logits), probs=torch.as_tensor(p.probabilities))
    torch.save(item, temp)
    os.link(temp, dest)
    temp.unlink()
    print("ready", i, recipe, arm, flush=True)


def compare(i: int, recipe: str, arm: str, dest: Path) -> bool:
    """Measure drift relative to the original archives, including any non-deterministic reductions."""
    branch = BASE if recipe == "main" else BASE / recipe
    score = {"main": "predict", "compact": "scores", "frame": "", "union": ""}[recipe]
    root = branch / "logits"
    if recipe == "main":
        root = root / "main"
    archive = root / f"{i}_17.pt"
    ref = branch / score / f"{i}.json"
    if not archive.is_file() or not ref.is_file() or not dest.is_file():
        print("pending", i, recipe, arm, flush=True)
        return False
    record = torch.load(dest, weights_only=True, map_location="cpu")
    prior = json.loads(ref.read_text())
    sel = prior["rows"][0]
    if (sel["trial"] != 17 or sel["assigned"] != record["assigned"] or sel["seed"] != record["seed"]
            or any(prior["meta"][k] != record[k] for k in ("idx", "suite", "dataset", "split"))):
        raise ValueError("Different context or split")
    key = "compact_" + arm if recipe == "compact" else arm
    values = torch.load(archive, weights_only=True, map_location="cuda")[key]
    saved = values.softmax(1).cpu()
    y, p = record.pop("logits"), record.pop("probs")
    record["max_logit_drift"] = float((values.cpu()-y).abs().max())
    record["max_probability_drift"] = float((saved-p).abs().max())
    record["changes"] = int((saved.argmax(1) != p.argmax(1)).sum())
    record["identical"] = torch.equal(y, values.cpu()) and torch.equal(p, saved)
    if recipe in ("frame", "union") and (not record["identical"] or fingerprint(y) != sel["hashes"][arm]):
        raise RuntimeError(("Standalone implementation changed prediction", i, recipe, arm))
    if dest.parent.name == "standalone_fixed":
        reference = BASE / "fixed" / "stable" / f"{i}.json"
        if not reference.is_file():
            return False
        audit = json.loads(reference.read_text())["rows"][0]
        if audit["assigned"] != record["assigned"] or audit["hashes"][key] != fingerprint(y):
            raise RuntimeError(("Standalone implementation changed stable prediction", i, recipe, arm))
        record["fixed_identical"] = True
    check = dest.with_suffix(".json")
    if check.exists():
        if json.loads(check.read_text()) != record:
            raise ValueError("Inconsistent replay")
    else:
        with check.open("x") as fp:
            json.dump(record, fp, allow_nan=False)
    print(i, recipe, arm, record["max_probability_drift"], record["changes"], flush=True)
    return True


def main() -> None:
    """Restrict to a predefined list of table dimensions unless smoke indices are explicit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("collect", "compare"))
    parser.add_argument("worker", type=int)
    parser.add_argument("workers", type=int)
    parser.add_argument("--ordered", action="store_true", help="Repeat compact inference against fixed reductions")
    parser.add_argument("--recipes", nargs="+", choices=("main", "compact", "frame", "union"), default=["main", "compact"])
    parser.add_argument("--indices", nargs="+", type=int)
    args = parser.parse_args()
    torch.set_num_threads(2)
    selected = args.indices or cases()
    jobs = manifest()
    out = BASE / "standalone_fixed" if args.ordered else OUT
    if args.ordered and args.recipes != ["compact"]:
        parser.error("--ordered requires --recipes compact")
    if {"union", "frame"}.intersection(args.recipes):
        if len(args.recipes) != 1:
            parser.error("Request one recipe at a time for the six matched arms")
        out = BASE / ("standalone_" + args.recipes[0])
    out.mkdir(exist_ok=True)
    pending = 0
    for i in selected[args.worker::args.workers]:
        for recipe in args.recipes:
            arms = ("late", "proposed")
            if recipe in ("frame", "union"):
                arms = ("raw", "prior", "direct", "write", "late", "proposed")
            for arm in arms:
                dest = out / f"{i}_{recipe}_{arm}.pt"
                if args.op == "collect":
                    if not dest.exists():
                        run(i, jobs[i][0], recipe, arm, dest)
                else:
                    pending += int(not compare(i, recipe, arm, dest))
                torch.cuda.empty_cache()
    print("missing", pending)


if __name__ == "__main__":
    main()
