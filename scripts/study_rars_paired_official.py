"""Official RARS readout supplement on A800. No benchmark-specific parameter choices.

    bash scripts/run_rars_unified.sh upbf1 4 4 1 study_rars_paired_official.py --watch 7200
    bash scripts/run_rars_unified.sh upbf2 4 4 1 study_rars_paired_official.py --reverse --watch 7200

Each completed split has an immutable tensor bundle (all three draws, all endpoints)
and a separate score+identity file. Resume only verified observations.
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
import study_rars_paired_observations as observed
from _rars_evidence_transform import regularize
from _rars_paired_refit import _score
from _rars_reg_data import file_hash
from _rars_reg_run import _claim, fingerprint as code_hash
from _rars_value_fit import Readout
from _rars_value_fixed import fixed_codes
from _rars_value_predict import collapse
from _rars_value_selection import select
from _rars_value_write import decode, encoded, open_heads, prior
from audit_rars_coded import _metrics
from compare_selective_paper import SEEDS, _bounded, bench
from study_rars_compact import _costs, read_forest
from study_rars_union import ROOT as PRIMARY
from study_rars_union_access import TAGS
from study_rars_union_inputs import FILES as PARENT_FILES
from study_rars_value import BASE, fingerprint, load_split, manifest, phase, receiver_order, restricted


# ---- Full fixed factorial. Existing reference endpoints must be reproduced bit for bit.
OUT = BASE / "paired_official"
FILES = (*observed.SOURCES, *PARENT_FILES, "study_rars_paired_official.py", "_rars_paired_refit.py",
         "_rars_evidence_transform.py", "_rars_value_predict.py", "_rars_value_ledger.py")
WEIGHTS = (60, 70, 80)
OUTPUTS = ("old", "paired")
STATES = ("off", "old", "paired")
TERMS = ("raw", "prior", "write", "write_new", "direct", "direct_new")
ARMS = (*TERMS, *(f"{w}/{s}/{m}" for w in WEIGHTS for s in OUTPUTS for m in STATES))
ANCHORS = {name: name for name in ("raw", "prior", "write", "direct")}
ANCHORS.update({f"{w}/old/{state}": method+("" if w == 60 else str(w))
                for w in WEIGHTS for state, method in (("off", "late"), ("old", "proposed"))})


def calibrations(
    target: Tensor,
    u: Tensor,
    order: Tensor,
    measurements: list,
    extension: list,
    meter: dict,
) -> tuple[Readout, Readout]:
    """Cross-fit the original system, then fit one additional query head without changing any support."""
    k = len(order)
    if len(target) != k or len(extension) != 5 or len(measurements) != 3:
        raise ValueError("Inconsistent partitions")
    with phase(meter, "base"):
        original = recipe.calibrate(target, u, order, measurements)
    with phase(meter, "extra"):
        active, held, whole = [regularize(g, "base_root") for g in measurements]
        expanded = regularize([g.to(target.device) for g in extension], "base_root")
        if any(a.shape != b.shape for a, b in zip(held, expanded, strict=True)):
            raise ValueError("Different observation dimensions")
        logits, parts = _score("paired", target, u, order, active, held, whole, expanded)
    new = Readout(torch.cat((original.logits[:k], logits)), torch.cat((original.parts[:k], parts)))
    if (not torch.equal(original.logits[:k], new.logits[:k]) or not torch.equal(original.parts[:k], new.parts[:k])
            or not torch.isfinite(new.logits).all() or not torch.isfinite(new.parts).all()):
        raise ValueError("Invalid query recalibration")
    return original, new


def _trial(
    meta: dict, anchor: dict, views: list, y: Tensor, pos: int, trial: int, bank: dict, identity: str,
) -> dict:
    x, q = views[0][0].x.float(), views[0][0].query.float()
    seed = bench._seed(meta["dataset"], meta["split"], trial)
    c = meta["c"]
    choice = select(x, y, seed)
    ids = choice.ids
    k = len(ids)
    order = receiver_order(ids, seed)
    if (fingerprint(ids) != anchor["assigned"] or fingerprint(order) != anchor["folds"] or trial != anchor["trial"]
            or seed != anchor["seed"] or k != (len(y)+3)//4 or anchor["k"] != k):
        raise ValueError("Incorrect ordered real rows")
    extra, held_records = observed.read(meta, x, y, ids, seed, pos, identity)
    stages, meter = {}, {}
    other, features, _ = core._fields(x, y, q, ids, seed, c, bank, pos, meta, stages)
    heads = open_heads(views, ids)
    pattern, tree = core.VARIANTS["forest"]
    with restricted(len(y)*c >= 1_000_000):
        design = [core._groups(block, pattern, tree) for block in features]
        del features
        old, paired = calibrations(y[ids], other, order, design, extra, meter)
        del design, extra
    predictions = {"raw": collapse(heads), "direct": old.logits[k:], "direct_new": paired.logits[k:]}
    field = recipe.categorical(y, y[ids], old, order)
    revised = recipe.categorical(y, y[ids], paired, order)
    original_hash = fingerprint(old.logits, old.parts)
    new_hash = fingerprint(paired.logits, paired.parts)
    if (original_hash != anchor["field"] or fingerprint(predictions["direct"]) != anchor["output"]
            or anchor["direct_weight"] != recipe.CLASS_WEIGHT or anchor["groups"] != 5
            or fingerprint(*(h.mapping for h in heads)) != anchor["code"]
            or not torch.equal(field.scores[:k], revised.scores[:k])
            or sum(sum(h.ctx.cost.values()) for h in heads) != anchor["neural"]
            or meter["base"]["matmul"] != anchor["calibration"]["matmul"]
            or int(choice.matrix) != anchor["selection"]):
        raise ValueError("Changed readout, support field, neural work or code")
    logits = {name: [] for name in STATES}
    evidence = []
    for j, h in enumerate(heads):
        delta, role, prefix = {}, f"head{j}", h.ctx.hidden[0]
        shift = prior(h.mapping[y], h.mapping[y[ids]], h.table.c)
        before = fingerprint(prefix, h.mapping, shift, h.raw, field.scores, order)
        if before != anchor["trace"][j]["view"]:
            raise ValueError("View identity drift")
        logits["off"].append(h.raw+shift)
        for name, signal in (("old", field), ("paired", revised)):
            with phase(meter.setdefault("writes", {}).setdefault(name, {}), role):
                change = recipe.update(prefix, signal)
            if meter["writes"][name][role]["matmul"] != anchor["writes"]["proposed"][role]["matmul"]:
                raise ValueError("Changed injection work")
            delta[name] = change
            result = h.ctx.evaluate(change[None])
            if result.key != h.ctx.key or result.cost != h.ctx.cost or result.k != k:
                raise ValueError("Changed the backbone")
            logits[name].append(result.logits+shift)
        if (not torch.equal(delta["old"][:k], delta["paired"][:k])
                or before != fingerprint(prefix, h.mapping, shift, h.raw, field.scores, order)
                or fingerprint(delta["old"]) != anchor["message"][role]):
            raise ValueError("Deep-write identity failure")
        evidence.append(dict(view=before, new_view=fingerprint(prefix, h.mapping, shift, h.raw, revised.scores, order),
                             support=fingerprint(delta["old"][:k]), old=fingerprint(delta["old"]),
                             paired=fingerprint(delta["paired"])))
    for state, name in zip(STATES, TERMS[1:4], strict=True):
        predictions[name] = collapse(heads, logits[state])
    for w in WEIGHTS:
        for readout, direct in zip(OUTPUTS, TERMS[4:], strict=True):
            for state in STATES:
                predictions[f"{w}/{readout}/{state}"] = decode(heads, logits[state], predictions[direct], w*.01)
    stamps = {name: fingerprint(t) for name, t in predictions.items()}
    if (set(predictions) != set(ARMS) or any(stamps[a] != anchor["hashes"][b] for a, b in ANCHORS.items())
            or original_hash != fingerprint(old.logits, old.parts) or new_hash != fingerprint(paired.logits, paired.parts)
            or not all(torch.isfinite(t).all() for t in predictions.values())):
        raise ValueError("Changed baseline prediction or evidence")
    return dict(certificate={**{k: anchor[k] for k in TAGS}, "field": original_hash, "new_field": new_hash,
                             "terms": evidence, "stages": meter, "held": held_records, "hashes": stamps},
                logits={name: t.contiguous().cpu().clone() for name, t in predictions.items()})



# ---- Seal all draw tensors before evaluating any branch
def ready(idx: int) -> bool:
    """Only completed calibration triples and their original inputs can be read."""
    return all(observed.location(idx, d, j).is_file() for d in range(3) for j in range(3))


def evaluate(idx: int, task: tuple, wide: bool, identity: str, measurement: str) -> dict:
    """Use the original outcome function once predictions are finalized."""
    parent = PRIMARY / f"{idx}.json"
    original = json.loads(parent.read_text())
    meta, old, y, classes, truth = load_split(idx, *task)
    if original["meta"] != meta or tuple(v["trial"] for v in original["rows"]) != tuple(SEEDS):
        raise ValueError("Split or trial inventory changed")
    receipt = dict(meta=meta, parent=file_hash(parent), worker=identity, source=measurement, lock=observed.LOCK)
    dest = OUT / f"{idx}.pt"
    if not dest.exists():
        bank = read_forest(meta, wide)
        views = encoded(old, y, len(classes))
        with fixed_codes(core) if meta["c"] > 10 else nullcontext():
            items = [_trial(meta, row, views, y, i, trial, bank, measurement)
                     for i, (trial, row) in enumerate(zip(SEEDS, original["rows"], strict=True))]
        tmp = dest.with_suffix(f".{os.getpid()}.partial")
        torch.save(dict(**receipt, items=items), tmp)
        os.link(tmp, dest)
        tmp.unlink()
        del bank, views, items
    tensors = torch.load(dest, map_location="cpu", weights_only=True)
    if any(tensors[k] != v for k, v in receipt.items()):
        raise ValueError("Immutable predictions do not belong to this protocol")
    rows = []
    for item, anchor in zip(tensors["items"], original["rows"], strict=True):
        trial, logits = item["certificate"], item["logits"]
        if (set(logits) != set(ARMS) or any(trial[k] != anchor[k] for k in TAGS)
                or any(fingerprint(v) != trial["hashes"][name] for name, v in logits.items())):
            raise ValueError("Sealed prediction was modified")
        scores = _metrics({name: v.cuda() for name, v in logits.items()}, truth, classes)
        if any(scores[a] != anchor["metrics"][b] for a, b in ANCHORS.items()):
            raise ValueError("Mismatch to original labels or predictions")
        rows.append(dict(**trial, metrics=scores))
    return dict(**receipt, rows=rows, prediction=file_hash(dest))


@torch.no_grad()
def main() -> None:
    """Schedule ready splits without speculating on metrics, using exclusive nonblocking claims."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", type=int, default=0)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    warnings.filterwarnings("once")
    jobs = manifest()
    shape = _costs(len(jobs))
    todo = sorted(args.indices or shape, key=lambda i: shape[i][0], reverse=not args.reverse)
    if min(args.watch, args.limit, min(todo)) < 0 or max(todo) >= 1340 or len(todo) != len(set(todo)):
        raise ValueError("Invalid schedule")
    identity, source = code_hash(FILES), code_hash(observed.SOURCES)
    print("validated decision", observed.decision(), "worker", identity, "observations", source, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    errors, done = 0, 0
    deadline = time.monotonic()+args.watch
    with _bounded(), patch.object(core, "metric", partial(core.metric, ordered=True)):
        while todo:
            pending = []
            for idx in todo:
                path = OUT / f"{idx}.json"
                if path.exists():
                    continue
                if not ready(idx):
                    pending.append(idx)
                    continue
                with _claim(path.with_suffix(".lock")) as owned:
                    if not owned or path.exists():
                        continue
                    start = time.monotonic()
                    print("begin", idx, jobs[idx][0]["dataset"], flush=True)
                    try:
                        doc = evaluate(idx, jobs[idx], shape[idx][1], identity, source)
                        tmp = path.with_suffix(f".{os.getpid()}.tmp")
                        tmp.write_text(json.dumps(doc, allow_nan=False))
                        os.link(tmp, path)
                        tmp.unlink()
                        done += 1
                        print("verified", idx, round(time.monotonic()-start, 2), flush=True)
                    except Exception:
                        traceback.print_exc()
                        errors += 1
                        if errors >= 2:
                            raise
                    torch.cuda.empty_cache()
                    if args.limit and done >= args.limit:
                        pending = []
                        break
            todo = pending
            if time.monotonic() >= deadline:
                break
            if todo:
                time.sleep(15)
    print("covered", done, "errors", errors, "waiting", len(todo), flush=True)
    if errors:
        raise RuntimeError("Review failed evaluations")


if __name__ == "__main__":
    main()
