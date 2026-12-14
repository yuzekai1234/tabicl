"""Official RARS rank-spline kernel supplement on A800. No benchmark-specific parameter choices.

    bash scripts/run_rars_unified.sh uscf1 4 4 1 study_rars_spline_official.py
    bash scripts/run_rars_unified.sh uscf2 4 4 1 study_rars_spline_official.py --reverse

Each completed split has an immutable tensor bundle (all three draws, all endpoints)
and a separate score+identity file. Resume only verified observations.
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
from _rars_spline_kernel import MAIN, extend
from _rars_spline_selected import measurement
from study_rars_reg_bank import ROOT
from study_rars_near_official import split_features
from study_rars_block_reads import _partition
from _rars_reg_data import file_hash
from _rars_reg_run import _claim, fingerprint as code_hash
from _rars_value_fit import Readout
from _rars_value_fixed import fixed_codes
from _rars_value_predict import collapse
from _rars_value_selection import select
from _rars_value_write import decode, encoded, open_heads, prior
from audit_rars_coded import _metrics
from compare_selective_paper import SEEDS, _bounded, bench
from study_rars_compact import _costs, bank_inputs, read_forest
from study_rars_union import ROOT as PRIMARY
from study_rars_union_access import TAGS
from study_rars_union_inputs import FILES as PARENT_FILES
from study_rars_value import BASE, fingerprint, load_split, manifest, phase, receiver_order, restricted


# ---- Full fixed factorial. Existing reference endpoints must be reproduced bit for bit.
OUT = BASE / "spline_official"
LOCK = "b1217cc57a20df7d09132a3842ced3454c9712d60616cb63f96bcb9f120db862"
OPTION = "main"
SOURCES = ("_rars_spline_kernel.py", "study_rars_spline_kernel.py", "study_rars_reg_spline_kernel.py",
           "report_rars_spline_kernel.py", "report_rars_signal_trials.py")
FILES = (*SOURCES, *PARENT_FILES, "_rars_spline_selected.py", "study_rars_near_official.py",
         "study_rars_spline_official.py", "_rars_value_read.py", "study_rars_compact.py",
         "_rars_evidence_transform.py", "_rars_value_predict.py", "_rars_value_ledger.py", "replay_rars_value.py",
         "study_rars_block_reads.py", "_rars_value_selection.py", "study_rars_value.py")
WEIGHTS = (60, 70, 80)
OUTPUTS = ("old", "spline")
STATES = ("off", "old", "spline")
TERMS = ("raw", "prior", "write", "write_new", "direct", "direct_new")
ARMS = (*TERMS, *(f"{w}/{s}/{m}" for w in WEIGHTS for s in OUTPUTS for m in STATES))
ANCHORS = {name: name for name in ("raw", "prior", "write", "direct")}
ANCHORS.update({f"{w}/old/{state}": method+("" if w == 60 else str(w))
                for w in WEIGHTS for state, method in (("off", "late"), ("old", "proposed"))})


def decision() -> str:
    """Accept the first option passing all three comparisons and the six-draw AUC guard."""
    path = ROOT / "uj_splk_repeat" / "manifest.json"
    data = json.loads(path.read_text())
    if (file_hash(path) != LOCK or data["code"] != code_hash(SOURCES)
            or any(file_hash(path.parent/k) != v for k, v in data["files"].items())):
        raise ValueError("Changed development evidence")
    import csv

    with (path.parent / "summary.csv").open() as stream:
        auc = {row["arm"]: float(row["gain"]) for row in csv.DictReader(stream)
               if row["study"] == "qsplk" and row["period"] == "all" and row["metric"] == "auc"
               and row["band"] == "tabarena" and row["contrast"] == "vs_locked"}
    viable = [a for a in MAIN if auc[a] > 0. and all(data["decisions"][period]["qsplk"]["vs_locked/"+a]
                                                    for period in ("first", "repeat", "all"))]
    if not viable or viable[0] != OPTION or data["advance"]["classification"] != OPTION:
        raise ValueError("Development decision changed")
    return LOCK


# ---- Same U -> A,Q and D -> Q maps. Each U receiver is absent from its reference.
def calibrations(
    x: Tensor, y: Tensor, q: Tensor, ids: Tensor, u: Tensor, order: Tensor,
    measurements: list, meter: dict, seed: int, c: int,
) -> tuple[Readout, Readout, list[dict]]:
    """Recover all ordered references and revise only the R group before recalibration."""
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
        z = measurement(a, y[fit], b, c, seed, OPTION, bill)
        if not torch.isfinite(z).all() or len(z) != len(b):
            raise ValueError("Invalid spline observation")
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
        group[3] = extend(m[3], {"mixed" if OPTION == "replace" else OPTION: z}, OPTION, 6, 3)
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
        old, spline, held_records = calibrations(x, y, q, ids, other, order, design, meter, seed, c)
        del design
    predictions = {"raw": collapse(heads), "direct": old.logits[k:], "direct_new": spline.logits[k:]}
    field = recipe.categorical(y, y[ids], old, order)
    revised = recipe.categorical(y, y[ids], spline, order)
    original_hash = fingerprint(old.logits, old.parts)
    new_hash = fingerprint(spline.logits, spline.parts)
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
        for name, signal in (("old", field), ("spline", revised)):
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
                             support=fingerprint(delta["old"][:k]), updated=fingerprint(delta["spline"][:k]),
                             old=fingerprint(delta["old"]),
                             spline=fingerprint(delta["spline"])))
    for state, name in zip(STATES, TERMS[1:4], strict=True):
        predictions[name] = collapse(heads, logits[state])
    for w in WEIGHTS:
        for readout, direct in zip(OUTPUTS, TERMS[4:], strict=True):
            for state in STATES:
                predictions[f"{w}/{readout}/{state}"] = decode(heads, logits[state], predictions[direct], w*.01)
    stamps = {name: fingerprint(t) for name, t in predictions.items()}
    if (set(predictions) != set(ARMS) or any(stamps[a] != anchor["hashes"][b] for a, b in ANCHORS.items())
            or original_hash != fingerprint(old.logits, old.parts) or new_hash != fingerprint(spline.logits, spline.parts)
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
