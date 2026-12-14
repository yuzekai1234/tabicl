"""Confirm one predeclared slope correction against bitwise paired original endpoints.

    bash scripts/run_rars_unified.sh usta1 4 4 1 study_rars_stable_write.py --indices 215 237
    bash scripts/run_rars_unified.sh usta2 4 4 1 study_rars_stable_write.py

Reuse the evidence receipts, support, coefficient, and both native-code
controls of study_rars_union.py. Measure every write independently.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
import json
import os
import time
import traceback
from unittest.mock import patch
import warnings

import torch
from torch import Tensor

import _rars_compact_score as core
import _rars_rei_recipe as recipe
from _rars_reg_run import _claim, fingerprint as code_hash
from _rars_stable_write import ARMS, update
from _rars_value_fixed import fixed_codes
from _rars_value_ledger import digest
from _rars_value_predict import collapse
from _rars_value_write import decode, encoded, prior
from audit_rars_coded import _metrics
from compare_selective_paper import SEEDS, _bounded
from study_rars_compact import _costs, read_forest
from study_rars_union import CORE, ROOT as PRIMARY, _read
from study_rars_union_access import TAGS
from study_rars_value import BASE, fingerprint, load_split, manifest, phase


# ---- Replay the ordered controls already present in the primary suite
OUT = BASE / "stable_write"
FILES = (
    "study_rars_stable_write.py", "_rars_stable_write.py", "study_rars_union.py", "_rars_press_gate.py",
    "_rars_compact_score.py", "_rars_rei_recipe.py", "_rars_unified.py", "_rars_value_write.py",
    "_rars_value_fixed.py", "_rars_value_fit.py", "_rars_frame_write.py",
)
CHECKS = (*CORE, "isometric", "isometric_write")
ALL = CHECKS+ARMS+tuple(x+"_write" for x in ARMS)


def _trial(
    meta: dict, original: dict, views: list, y: Tensor, position: int, trial: int, bank: dict,
) -> tuple[dict, dict]:
    info, heads, target, order, score = _read(position, trial, meta, views, y, bank)
    k, c = len(target), score.logits.size(1)
    direct = score.logits[k:]
    field = recipe.categorical(y, target, score, order)
    evidence = fingerprint(score.logits, score.parts)
    if (any(info[key] != original[key] for key in TAGS) or original["direct_weight"] != recipe.CLASS_WEIGHT
            or k != (len(y)+3)//4 or evidence != original["field"] or fingerprint(direct) != original["output"]):
        raise ValueError("Changed support, code or evidence")
    values = {key: [] for key in ("late", "proposed", "isometric", *ARMS)}
    work, changes, coeff = {}, {}, {}
    for j, h in enumerate(heads):
        offset = prior(h.mapping[y], h.mapping[target], h.table.c)
        hidden = h.ctx.hidden[0]
        before = fingerprint(hidden, h.mapping, offset, h.raw, field.scores, order)
        if before != original["trace"][j]["view"]:
            raise ValueError("View digest mismatch")
        values["late"].append(h.raw+offset)
        view = "head"+str(j)
        work[view], changes[view], coeff[view] = {}, {}, {}
        for name in ("proposed", "isometric", *ARMS):
            with phase(work[view], name):
                if name in ARMS:
                    d, g = update(hidden, field, recipe.LAMBDA, name)
                else:
                    d = recipe.update(hidden, field, name)
            if name in ARMS:
                coeff[view][name] = g.tolist()
                # inv_ex is listed separately as other_linalg_calls by the original matrix meter.
                sizes = [min(n, hidden.size(1)) for n in ((k+1)//2, k//2, k) if n > 1]
                work[view][name]["inverse_est"] = sum(round(8.*n**3/3.) for n in sizes)
            change = fingerprint(d)
            if name == "proposed" and change != original["message"][view]:
                raise ValueError("Changed reference displacement")
            changes[view][name] = change
            out = h.ctx.evaluate(d[None])
            if out.k != k or out.key != h.ctx.key or out.cost != h.ctx.cost:
                raise ValueError("Changed neural cost or support")
            values[name].append(out.logits+offset)
            del out, d
        if fingerprint(hidden, h.mapping, offset, h.raw, field.scores, order) != before:
            raise ValueError("Native view changed")
        if any(coeff[view][key] != coeff[view]["corrected"] for key in ARMS if key != "skill"):
            raise ValueError("Correction coefficient changed")
    result = {"raw": collapse(heads), "direct": direct}
    for name, fields in values.items():
        result[name] = decode(heads, fields, direct, recipe.CLASS_WEIGHT)
        key = {"late": "prior", "proposed": "write"}.get(name, name+"_write")
        result[key] = collapse(heads, fields)
    stamps = {name: fingerprint(v) for name, v in result.items()}
    if (set(result) != set(ALL) or any(stamps[n] != original["hashes"][n] for n in CHECKS)
            or not all(torch.isfinite(t).all() for t in result.values())
            or fingerprint(score.logits, score.parts) != evidence):
        raise ValueError("Reference endpoint changed")
    rec = dict(**{t: info[t] for t in TAGS}, field=evidence, output=stamps["direct"], weight=recipe.CLASS_WEIGHT,
               hashes=stamps, work=work, changes=changes, factors=coeff)
    return result, rec


def evaluate(idx: int, task: tuple, wide: bool, identity: str) -> dict:
    """Evaluate outputs after all arms have been built without query outcomes."""
    meta, old, y, classes, truth = load_split(idx, *task)
    path = PRIMARY / f"{idx}.json"
    ref = json.loads(path.read_text())
    if ref["meta"] != meta:
        raise ValueError("Different primary split")
    views = encoded(old, y, len(classes))
    bank = read_forest(meta, wide)
    rows = []
    with fixed_codes(core) if meta["c"] > 10 else nullcontext():
        for i, (trial, original) in enumerate(zip(SEEDS, ref["rows"], strict=True)):
            result, receipt = _trial(meta, original, views, y, i, trial, bank)
            receipt["metrics"] = _metrics(result, truth, classes)
            if any(receipt["metrics"][method] != original["metrics"][method] for method in CHECKS):
                raise ValueError("Original score changed")
            rows.append(receipt)
            del result
    return dict(meta=meta, rows=rows, main_sha=digest(path), code_sha=identity)


@torch.no_grad()
def main() -> None:
    """Take unfinished official trials in descending order of estimated cost."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    jobs, done, errors = manifest(), 0, 0
    shape = _costs(len(jobs))
    identity = code_hash(FILES)
    queue = sorted(args.indices or shape, key=lambda i: shape[i][0], reverse=not args.reverse)
    with _bounded(), patch.object(core, "metric", partial(core.metric, ordered=True)):
        for idx in queue:
            path = OUT / f"{idx}.json"
            if path.exists():
                continue
            with _claim(path.with_suffix(".lock")) as owned:
                if path.exists() or not owned:
                    continue
                start = time.monotonic()
                print("begin", idx, jobs[idx][0]["dataset"], flush=True)
                try:
                    record = evaluate(idx, jobs[idx], shape[idx][1], identity)
                    tmp = path.with_suffix(f".{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(record, allow_nan=False))
                    os.link(tmp, path)
                    tmp.unlink()
                    print("done", idx, round(time.monotonic()-start, 3), flush=True)
                    done += 1
                except Exception:
                    errors += 1
                    traceback.print_exc()
                    if errors >= 2:
                        raise
                torch.cuda.empty_cache()
    print("verified", done, "errors", errors)
    if errors:
        raise RuntimeError("Unverified comparisons")


if __name__ == "__main__":
    main()
