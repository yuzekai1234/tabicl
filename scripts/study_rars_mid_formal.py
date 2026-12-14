"""Revisit the predeclared sixth-layer key bias on all official classification draws.

    bash scripts/run_rars_unified.sh umc1 4 4 1 study_rars_mid_formal.py --indices 215 237
    bash scripts/run_rars_unified.sh umc2 4 4 1 study_rars_mid_formal.py

Match the paired official replay of study_rars_stable_write.py. No weight
selection and no path has access to test labels or to a different support.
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
from _rars_midpoint_bias import FIELDS, PLANS, forward
from _rars_mirror_attention import categorical
from _rars_value_fixed import fixed_codes
from _rars_value_ledger import digest
from _rars_value_predict import collapse
from _rars_value_write import decode, encoded, prior
from audit_rars_coded import _metrics
from compare_selective_paper import SEEDS, _bounded
from study_rars_compact import _costs, read_forest
from study_rars_union import CORE, ROOT as PRIMARY, _read
from study_rars_union_access import TAGS
from study_rars_value import BASE, fingerprint, load_split, manifest


# ---- Use the frozen natural trajectories and one 2x2 factorial. The six controls are immutable.
OUT = BASE / "midpoint_b"
FILES = (
    "study_rars_mid_formal.py", "_rars_midpoint_bias.py", "study_rars_union.py", "_rars_mirror_attention.py",
    "_rars_compact_score.py", "_rars_rei_recipe.py", "_rars_unified.py", "_rars_value_write.py",
    "_rars_value_fixed.py", "_rars_value_fit.py", "_rars_frame_write.py",
)
ARMS = ("base_pad", "base_uniform", "pad", "uniform")
CHECKS = CORE
ALL = CORE+ARMS+tuple(x+"_write" for x in ARMS)


def _states(active: Tensor, hidden: Tensor, d: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Keep the original label stream and the rounding of the native model."""
    if len(hidden) != 1 or active.shape != hidden[:, :k].shape or d.shape != hidden[0].shape:
        raise ValueError("Different support width")
    query = hidden[:, k:]
    return (torch.cat((active, query), dim=1),
            torch.cat(((active.float()+d[None, :k]).to(active.dtype),
                       (query.float()+d[None, k:]).to(query.dtype)), dim=1))


def _factorial(h: object, k: int, d: Tensor, labels: Tensor, prob: Tensor) -> tuple[dict, dict]:
    """One forward per treatment with the same frozen decoder and class vocabulary."""
    pred = h.table.model.icl_predictor
    costs, outputs = {}, {}
    with torch.autocast(d.device.type, enabled=h.table.config.ICL_CONFIG.use_amp):
        off, on = _states(h.ctx.active, h.ctx.hidden, d, k)
        for arm in ("late", "proposed", *ARMS):
            source = off if arm in ("late", "base_pad", "base_uniform") else on
            # The mirror study also uses "late" for an intervention at block 11.
            # In the official recipe "late" always means no write and no bias.
            plan = PLANS[arm] if arm in ARMS else (0, "")
            logits, bill = forward(pred, source, labels, prob, *plan)
            outputs[arm] = logits[0, k:, :h.table.c].float()/h.table.clf.softmax_temperature
            if bill is not None:
                costs[arm] = bill
    if set(costs) != set(ARMS) or len(set(costs.values())) != 1:
        raise ValueError(("Nonidentical padded computations", costs))
    if not torch.equal(outputs["late"], h.raw):
        raise ValueError("Changed natural state without injection")
    return outputs, dict(zip(FIELDS, costs["uniform"], strict=True))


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
    p = (score.logits-prior(y, target, c)).softmax(1)
    labels, prob = categorical(target, p)
    values = {key: [] for key in ("late", "proposed", *ARMS)}
    work, changes = {}, {}
    marker = fingerprint(labels, prob)
    for j, h in enumerate(heads):
        offset = prior(h.mapping[y], h.mapping[target], h.table.c)
        hidden = h.ctx.hidden[0]
        before = fingerprint(hidden, h.mapping, offset, h.raw, field.scores, order)
        view = "head"+str(j)
        d = recipe.update(hidden, field)
        if before != original["trace"][j]["view"] or fingerprint(d) != original["message"][view]:
            raise ValueError("View or displacement changed")
        outputs, bill = _factorial(h, k, d, labels, prob)
        work[view], changes[view] = bill, fingerprint(d)
        for name, value in outputs.items():
            values[name].append(value+offset)
        if (fingerprint(hidden, h.mapping, offset, h.raw, field.scores, order) != before
                or fingerprint(labels, prob) != marker):
            raise ValueError("Input mutation")
        del outputs, d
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
               hashes=stamps, work=work, changes=changes, marker=marker)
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
