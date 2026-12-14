"""Same-evidence preprocessed input ablations under the frozen classifier on A800.

    bash scripts/run_rars_unified.sh cin01 4 4 1 study_rars_union_inputs.py --indices 2 106 237
    bash scripts/run_rars_unified.sh cin02 4 4 1 study_rars_union_inputs.py

Separate invisible and active controls of the same width. Retain both the
forecasts without a final fusion and those decoded at the same fixed weight.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
import json
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch
import warnings

import torch
from torch import Tensor

import _rars_compact_score as core
import _rars_rei_recipe as recipe
from _rars_append_inputs import CATEGORY, features, matched
from _rars_reg_run import _claim, fingerprint as code_hash
from _rars_value_fixed import fixed_codes
from _rars_value_ledger import digest
from _rars_value_predict import collapse
from _rars_value_write import decode, encoded, prior
from audit_rars_append import _Augmented
from audit_rars_coded import _metrics
from compare_selective_paper import SEEDS, _bounded
from study_rars_compact import _costs, read_forest
from study_rars_union import CORE, ROOT as PRIMARY, _read
from study_rars_union_access import TAGS
from study_rars_value import BASE, fingerprint, load_split, manifest


# ---- Replay the ordered controls already present in the primary suite
OUT = BASE / "union_inputs"
FILES = (
    "study_rars_union_inputs.py", "_rars_append_inputs.py", "study_rars_union.py", "audit_rars_append.py",
    "_rars_compact_score.py", "_rars_rei_recipe.py", "_rars_unified.py", "_rars_value_write.py",
    "_rars_value_fixed.py", "_rars_value_fit.py", "_rars_frame_write.py",
)
ARMS = tuple(tag+suffix for tag in CATEGORY for suffix in ("", "_only"))


def _trial(
    meta: dict, original: dict, views: list, y: Tensor, position: int, trial: int, bank: dict,
) -> tuple[dict, dict]:
    info, heads, target, order, score = _read(position, trial, meta, views, y, bank)
    k, c = len(target), score.logits.size(1)
    direct = score.logits[k:]
    field = recipe.categorical(y, target, score, order)
    p = (score.logits-prior(y, target, c)).softmax(1)
    evidence = fingerprint(score.logits, score.parts)
    if (any(info[key] != original[key] for key in TAGS) or original["direct_weight"] != recipe.CLASS_WEIGHT
            or k != (len(y)+3)//4 or evidence != original["field"] or fingerprint(direct) != original["output"]):
        raise ValueError("Changed support, code or evidence")
    values = {key: [] for key in ("late", "proposed", *CATEGORY)}
    bill = {key: 0 for key in CATEGORY}
    sources = features(field, p, group=heads[0].table.spec.group_size)
    if tuple(sources) != CATEGORY:
        raise ValueError("Missing input level")
    for j, h in enumerate(heads):
        offset = prior(h.mapping[y], h.mapping[target], h.table.c)
        before = fingerprint(h.ctx.hidden[0], h.mapping, offset, h.raw, field.scores, order)
        d = recipe.update(h.ctx.hidden[0], field)
        if before != original["trace"][j]["view"] or fingerprint(d) != original["message"]["head"+str(j)]:
            raise ValueError("Feature replay mismatch")
        values["late"].append(h.raw+offset)
        values["proposed"].append(h.ctx.evaluate(d[None]).logits+offset)
        for tag, extra in sources.items():
            alt = _Augmented(h, extra).evaluate()
            if alt.k != k or alt.key != h.ctx.key:
                raise ValueError("Real context changed")
            bill[tag] += sum(alt.cost.values())
            values[tag].append(alt.logits+offset)
            del alt
        if fingerprint(h.ctx.hidden[0], h.mapping, offset, h.raw, field.scores, order) != before:
            raise ValueError("Modified native view or signal")
    matched(bill)
    result = {"raw": collapse(heads), "direct": direct}
    for name, fields in values.items():
        result[name] = decode(heads, fields, direct, recipe.CLASS_WEIGHT)
        key = {"late": "prior", "proposed": "write"}.get(name, name+"_only")
        result[key] = collapse(heads, fields)
    stamps = {name: fingerprint(v) for name, v in result.items()}
    if (set(result) != set(CORE+ARMS) or any(stamps[n] != original["hashes"][n] for n in CORE)
            or not all(torch.isfinite(t).all() for t in result.values())
            or fingerprint(score.logits, score.parts) != evidence):
        raise ValueError("Input control changed original output")
    rec = dict(**{t: info[t] for t in TAGS}, field=evidence, output=stamps["direct"], weight=recipe.CLASS_WEIGHT,
               hashes=stamps, extra={tag: list(t.shape[1:]) for tag, t in sources.items()}, neural_inputs=bill)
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
            if any(receipt["metrics"][method] != original["metrics"][method] for method in CORE):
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
