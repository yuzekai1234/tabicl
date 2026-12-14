"""Official RARS local kernel supplement on A800. No benchmark-specific parameter choices.

    bash scripts/run_rars_unified.sh uncf1 4 4 1 study_rars_near_official.py
    bash scripts/run_rars_unified.sh uncf2 4 4 1 study_rars_near_official.py --reverse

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

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import Tensor

import _rars_compact_score as core
import _rars_rei_recipe as recipe
from _rars_neighborhood import MAIN, _center, _discrete, _map, extend, nearby
from replay_rars_value import inputs as talent_inputs
from study_rars_reg_bank import ROOT
from study_rars_block_reads import _partition
from study_rars_joint import _views
from _rars_reg_data import file_hash
from _rars_reg_run import _claim, fingerprint as code_hash
from _rars_value_fit import Readout
from _rars_value_fixed import fixed_codes
from _rars_value_predict import collapse
from _rars_value_selection import select
from _rars_value_write import decode, encoded, open_heads, prior
from audit_rars_coded import _metrics
from compare_selective_paper import SEEDS, _bounded, bench, scale
from study_rars_compact import _costs, bank_inputs, read_forest
from study_rars_union import ROOT as PRIMARY
from study_rars_union_access import TAGS
from study_rars_union_inputs import FILES as PARENT_FILES
from study_rars_value import BASE, fingerprint, load_split, manifest, phase, receiver_order, restricted


# ---- Full fixed factorial. Existing reference endpoints must be reproduced bit for bit.
OUT = BASE / "near_official"
LOCK = "8d4e8d0e49579566066745a9875d3db071ec8f341e84eeb53961958e84f73e22"
SOURCES = ("_rars_neighborhood.py", "study_rars_neighborhood.py", "study_rars_reg_neighborhood.py",
           "report_rars_neighborhood.py", "report_rars_signal_trials.py")
FILES = (*SOURCES, *PARENT_FILES, "study_rars_near_official.py", "_rars_value_read.py", "study_rars_compact.py",
         "_rars_evidence_transform.py", "_rars_value_predict.py", "_rars_value_ledger.py", "replay_rars_value.py",
         "study_rars_block_reads.py", "_rars_value_selection.py", "study_rars_value.py")
WEIGHTS = (60, 70, 80)
OUTPUTS = ("old", "near")
STATES = ("off", "old", "near")
TERMS = ("raw", "prior", "write", "write_new", "direct", "direct_new")
ARMS = (*TERMS, *(f"{w}/{s}/{m}" for w in WEIGHTS for s in OUTPUTS for m in STATES))
ANCHORS = {name: name for name in ("raw", "prior", "write", "direct")}
ANCHORS.update({f"{w}/old/{state}": method+("" if w == 60 else str(w))
                for w in WEIGHTS for state, method in (("off", "late"), ("old", "proposed"))})


def decision() -> str:
    """Bind the same-width substitution to the archived training-only development decision."""
    path = ROOT / "uj_near_repeat" / "manifest.json"
    data = json.loads(path.read_text())
    viable = [a for a in MAIN if all(data["decisions"][period]["qnear"]["vs_locked/"+a]
                                    for period in ("first", "repeat", "all"))]
    if (not viable or viable[0] != "replace" or file_hash(path) != LOCK or data["code"] != code_hash(SOURCES)
            or any(file_hash(path.parent/k) != v for k, v in data["files"].items())):
        raise ValueError("Development decision changed")
    return LOCK


def split_features(idx: int, task: dict, j: int) -> tuple:
    """No TALENT test labels. Select TabArena training targets from the joint parquet by training indices."""
    suite, name = task["suite"], task["dataset"]
    if suite == "talent":
        if j:
            raise ValueError("No second split")
        x, y, q, split = talent_inputs(task)
        tr, te = np.arange(len(x)), np.arange(len(q))
    else:
        stem = scale.BENCH / "tabarena" / f"{int(task['openml'])}_{name}"
        hit = [v for v in json.loads(Path(f"{stem}_splits.json").read_text())["splits"] if v["repeat"] < 10][j]
        split = f"r{hit['repeat']}f{hit['fold']}"
        tr, te = np.asarray(hit["train"]), np.asarray(hit["test"])
        if np.intersect1d(tr, te).size:
            raise ValueError("Split collision")
        raw = pd.read_parquet(f"{stem}.parquet")
        y = raw[bench.TARGET].iloc[tr].astype(str).to_numpy()
        raw = raw.drop(columns=bench.TARGET)
        x, q = raw.iloc[tr], raw.iloc[te]
    classes, codes = np.unique(y, return_inverse=True)
    views = _views(x, y, q, classes)
    labels = torch.as_tensor(codes, device="cuda", dtype=torch.long)
    meta = dict(idx=idx, suite=suite, dataset=name, split=split, n=len(y), q=len(q),
                d=int(x.shape[1]), c=len(classes), row_key=scale._key(suite, name, split, tr, te),
                features=fingerprint(views[0][0].x, labels, views[0][0].query))
    return meta, views, labels, classes


# ---- Same U -> A,Q and D -> Q maps. Each U receiver is absent from its reference.
def measure(x: Tensor, y: Tensor, q: Tensor, c: int, work: dict) -> Tensor:
    """Compute only the selected localized R stage. Duplicate work is charged conservatively."""
    with phase(work, "metric"):
        a, b, metric, prior = _discrete(x, y, q, c)
        target = F.one_hot(y, c).float()
    with phase(work, "transform"):
        train, dest = _map(a, metric), _map(b, metric)
    with phase(work, "local"):
        v = nearby(train, target, dest, "add").float()
        return _center(torch.stack((v, (v.clamp_min(0)+.01/c).log(), 2.*torch.asinh(8.*(v-prior))), 2))


def calibrations(
    x: Tensor, y: Tensor, q: Tensor, ids: Tensor, u: Tensor, order: Tensor,
    measurements: list, meter: dict, seed: int, c: int,
) -> tuple[Readout, Readout, list[dict]]:
    """Recover all ordered references and replace only three coordinates before refitting."""
    raw, other, dest, folds = bank_inputs(x, y, q, ids, seed)
    if not torch.equal(u, other) or not torch.equal(torch.unique(ids, sorted=True), ids):
        raise ValueError("Receiver mismatch")
    with phase(meter, "base"):
        original = recipe.calibrate(y[ids], u, order, measurements)
    records = []
    support = torch.ones(len(y), dtype=torch.bool, device=y.device)
    support[ids] = False
    us = torch.where(support)[0]

    def source(a: Tensor, b: Tensor, fit: Tensor, recv: Tensor, name: str) -> Tensor:
        bill = {}
        z = measure(a, y[fit], b, c, bill)
        if not torch.isfinite(z).all() or len(z) != len(b):
            raise ValueError("Invalid local observation")
        records.append(dict(work=bill, ref=name, refs=len(fit), rows=len(b), positions=fingerprint(fit, recv),
                            hash=fingerprint(z)))
        return z

    query_positions = torch.arange(len(y), len(y)+len(q), device=y.device)
    a = source(raw, dest, us, torch.cat((ids, query_positions)), "omitted")
    b = raw.new_empty(len(u), c, 3)
    for j, (keep, hold) in enumerate(_partition(folds, len(u)), 1):
        b[hold] = source(raw[keep], raw[hold], us[keep], us[hold], f"fold{j}")
    n = source(x, q, torch.arange(len(y), device=y.device), query_positions, "whole")
    revised = []
    for m, z in zip(measurements, (a, b, n), strict=True):
        if m[3].shape != (*z.shape[:2], 9):
            raise ValueError("Wrong original stage")
        group = list(m)
        group[3] = extend(m[3], {"add": z}, "replace", 6, 3)
        revised.append(group)
    with phase(meter, "extra"):
        new = recipe.calibrate(y[ids], u, order, revised)
    if not torch.isfinite(new.logits).all() or not torch.isfinite(new.parts).all():
        raise ValueError("Invalid recalibration")
    return original, new, records


def _trial(
    meta: dict, anchor: dict, views: list, y: Tensor, pos: int, trial: int, bank: dict,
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
    stages, meter = {}, {}
    other, features, _ = core._fields(x, y, q, ids, seed, c, bank, pos, meta, stages)
    heads = open_heads(views, ids)
    pattern, tree = core.VARIANTS["forest"]
    with restricted(len(y)*c >= 1_000_000):
        design = [core._groups(block, pattern, tree) for block in features]
        del features
        old, near, held_records = calibrations(x, y, q, ids, other, order, design, meter, seed, c)
        del design
    predictions = {"raw": collapse(heads), "direct": old.logits[k:], "direct_new": near.logits[k:]}
    field = recipe.categorical(y, y[ids], old, order)
    revised = recipe.categorical(y, y[ids], near, order)
    original_hash = fingerprint(old.logits, old.parts)
    new_hash = fingerprint(near.logits, near.parts)
    if (original_hash != anchor["field"] or fingerprint(predictions["direct"]) != anchor["output"]
            or anchor["direct_weight"] != recipe.CLASS_WEIGHT or anchor["groups"] != 5
            or fingerprint(*(h.mapping for h in heads)) != anchor["code"]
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
        for name, signal in (("old", field), ("near", revised)):
            with phase(meter.setdefault("writes", {}).setdefault(name, {}), role):
                change = recipe.update(prefix, signal)
            if meter["writes"][name][role]["matmul"] != anchor["writes"]["proposed"][role]["matmul"]:
                raise ValueError("Changed injection work")
            delta[name] = change
            result = h.ctx.evaluate(change[None])
            if result.key != h.ctx.key or result.cost != h.ctx.cost or result.k != k:
                raise ValueError("Changed the backbone")
            logits[name].append(result.logits+shift)
        if (before != fingerprint(prefix, h.mapping, shift, h.raw, field.scores, order)
                or fingerprint(delta["old"]) != anchor["message"][role]):
            raise ValueError("Deep-write identity failure")
        evidence.append(dict(view=before, new_view=fingerprint(prefix, h.mapping, shift, h.raw, revised.scores, order),
                             support=fingerprint(delta["old"][:k]), updated=fingerprint(delta["near"][:k]),
                             old=fingerprint(delta["old"]),
                             near=fingerprint(delta["near"])))
    for state, name in zip(STATES, TERMS[1:4], strict=True):
        predictions[name] = collapse(heads, logits[state])
    for w in WEIGHTS:
        for readout, direct in zip(OUTPUTS, TERMS[4:], strict=True):
            for state in STATES:
                predictions[f"{w}/{readout}/{state}"] = decode(heads, logits[state], predictions[direct], w*.01)
    stamps = {name: fingerprint(t) for name, t in predictions.items()}
    if (set(predictions) != set(ARMS) or any(stamps[a] != anchor["hashes"][b] for a, b in ANCHORS.items())
            or original_hash != fingerprint(old.logits, old.parts) or new_hash != fingerprint(near.logits, near.parts)
            or not all(torch.isfinite(t).all() for t in predictions.values())):
        raise ValueError("Changed baseline prediction or evidence")
    return dict(certificate={**{k: anchor[k] for k in TAGS}, "field": original_hash, "new_field": new_hash,
                             "terms": evidence, "stages": meter, "held": held_records, "hashes": stamps},
                logits={name: t.contiguous().cpu().clone() for name, t in predictions.items()})



# ---- Seal all draw tensors before evaluating any branch
def evaluate(idx: int, task: tuple, wide: bool, identity: str, measurement: str, score: bool) -> dict:
    """Generate predictions in one process and check metrics only in a later, explicitly separate run."""
    parent = PRIMARY / f"{idx}.json"
    original = json.loads(parent.read_text())
    meta, old, y, classes = split_features(idx, *task)
    if original["meta"] != meta or tuple(v["trial"] for v in original["rows"]) != tuple(SEEDS):
        raise ValueError("Split or trial inventory changed")
    receipt = dict(meta=meta, parent=file_hash(parent), worker=identity, source=measurement, lock=LOCK)
    dest = OUT / f"{idx}.pt"
    if not score and not dest.exists():
        bank = read_forest(meta, wide)
        views = encoded(old, y, len(classes))
        with fixed_codes(core) if meta["c"] > 10 else nullcontext():
            items = [_trial(meta, row, views, y, i, trial, bank)
                     for i, (trial, row) in enumerate(zip(SEEDS, original["rows"], strict=True))]
        tmp = dest.with_suffix(f".{os.getpid()}.partial")
        torch.save(dict(**receipt, items=items), tmp)
        os.link(tmp, dest)
        tmp.unlink()
        del bank, views, items
    tensors = torch.load(dest, map_location="cpu", weights_only=True)
    if any(tensors[k] != v for k, v in receipt.items()):
        raise ValueError("Immutable predictions do not belong to this protocol")
    if score:
        signed = json.loads(dest.with_suffix(".sealed").read_text())
        if signed != dict(**receipt, prediction=file_hash(dest)):
            raise ValueError("Missing sealed record")
        repeated, _, _, _, truth = load_split(idx, *task)
        if repeated != meta:
            raise ValueError("Different outcomes")
    rows = []
    for item, anchor in zip(tensors["items"], original["rows"], strict=True):
        trial, logits = item["certificate"], item["logits"]
        if (set(logits) != set(ARMS) or any(trial[k] != anchor[k] for k in TAGS)
                or any(fingerprint(v) != trial["hashes"][name] for name, v in logits.items())):
            raise ValueError("Sealed prediction was modified")
        if not score:
            continue
        scores = _metrics({name: v.cuda() for name, v in logits.items()}, truth, classes)
        if any(scores[a] != anchor["metrics"][b] for a, b in ANCHORS.items()):
            raise ValueError("Mismatch to original labels or predictions")
        rows.append(dict(**trial, metrics=scores))
    if score:
        return dict(**receipt, rows=rows, prediction=file_hash(dest))
    return dict(**receipt, prediction=file_hash(dest))


@torch.no_grad()
def main() -> None:
    """Schedule ready splits without speculating on metrics, using exclusive nonblocking claims."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    warnings.filterwarnings("once")
    jobs = manifest()
    shape = _costs(len(jobs))
    todo = sorted(args.indices or shape, key=lambda i: shape[i][0], reverse=not args.reverse)
    if min(args.limit, min(todo)) < 0 or max(todo) >= 1340 or len(todo) != len(set(todo)):
        raise ValueError("Invalid schedule")
    identity, source = code_hash(FILES), code_hash(SOURCES)
    print("validated decision", decision(), "worker", identity, "observations", source, flush=True)
    OUT.mkdir(exist_ok=True, parents=True)
    errors, done = 0, 0
    if args.score:
        for idx in range(1340):
            path = OUT / f"{idx}.sealed"
            if not path.is_file() or not path.with_suffix(".pt").is_file():
                raise ValueError(("Incomplete prediction inventory", idx))
            seal = json.loads(path.read_text())
            if (seal["source"], seal["worker"], seal["lock"], seal["meta"]["idx"]) != (source, identity, LOCK, idx):
                raise ValueError("Stale worker")
    ext = ".json" if args.score else ".sealed"
    with _bounded(), patch.object(core, "metric", partial(core.metric, ordered=True)):
        for idx in todo:
            path = OUT / (str(idx)+ext)
            if path.exists():
                continue
            with _claim(path.with_suffix(".lock")) as owned:
                if not owned or path.exists():
                    continue
                start = time.monotonic()
                print("begin", idx, jobs[idx][0]["dataset"], flush=True)
                try:
                    doc = evaluate(idx, jobs[idx], shape[idx][1], identity, source, args.score)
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
                    break
    print("covered", done, "errors", errors, flush=True)
    if errors:
        raise RuntimeError("Review failed evaluations")


if __name__ == "__main__":
    main()
