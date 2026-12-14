"""Independently verify the promoted regression readout variants on A800.

    bash scripts/run_rars_unified.sh uprcheck1 4 4 1 study_rars_reg_confirm.py --panel check
    python scripts/report_rars_reg_confirm.py --panel check

New predictions never use query outcomes. A validation or full run requires
the previous, immutable development reports and the audited old trajectories.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import CHECKSUM, Table, Task, file_hash, inputs
from _rars_reg_model import Frozen, stages, views
from _rars_reg_reader import Evidence
from _rars_reg_run import Prediction, _claim, destination, fingerprint, read_result, requested, write_result
from _rars_reg_sources import evaluate_sources
from predict_rars_continuous import _endpoint, _message, digest
from study_rars_paired_refit import CODE, _continuous
from study_rars_refit_cache import _check
from study_rars_reg_bank import ROOT, SOURCE, atomic, recover, result_path, schedule, selection
from study_rars_reg_refit import FILES as DEV_FILES, MAIN, calibrated
from study_rars_reg_union import FILES, FOLDER


OUT = ROOT / "reg_confirm"
PRIMARY = "read_frozen"
PROTOCOLS = ("single", "paper")
SOURCES = (*FILES, *DEV_FILES, "study_rars_refit_cache.py", "study_rars_reg_confirm.py")
BASE = ("subset", "reader", "write", "late", "fixed", "matched", "proposed")


# ---- Promotion is decided by previously written reports, never by the current evaluation set
def modes(panel: str) -> tuple[str, ...]:
    """Read both gates and require unchanged worker and reported artifacts."""
    common = set(MAIN)
    for i, protocol in enumerate(PROTOCOLS, start=1):
        folder = ROOT / ("rprf"+str(i)) / "report"
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["protocol"] != protocol or manifest["worker"] != fingerprint(DEV_FILES):
            raise ValueError("Unexpected development worker")
        for name, value in manifest["artifacts"].items():
            if file_hash(folder / name) != value:
                raise ValueError("Altered development report")
        common &= {k for k, ok in manifest["decision"].items() if ok}
    if panel == "formal":
        root = OUT / "check_report"
        gate = json.loads((root / "manifest.json").read_text())
        if (not gate["advance"] or PRIMARY not in common or gate["worker"] != fingerprint(SOURCES)
                or any(file_hash(root / k) != v for k, v in gate["artifacts"].items())):
            raise ValueError("No approval from the fixed validation gate")
        return (PRIMARY,)
    if panel != "check" or not common:
        raise ValueError("No valid candidate or evaluation panel")
    return tuple(name for name in MAIN if name in common)


# ---- The corrected coefficients use a fixed support and all original risk calibration
def _recompute(task: Task, trial: int, table: Table, key: str, labels: tuple[str, ...]) -> dict:
    ids, read, basis, coeff = recover(table, key, task, trial)
    hold, seed = selection(table, task, trial)
    if not np.array_equal(ids, hold):
        raise ValueError("Changed sampling")
    bank = _continuous(task, trial)
    if (bank["code"] != CODE or bank["trial"] != trial or bank["key"] != key or bank["seed"] != seed
            or bank["names"] != list(read.weights) or not np.array_equal(ids, bank["ids"].numpy())
            or len(set(bank["subsets"])) != 3 or sum(bank["sizes"]) != len(table.y)-len(ids)):
        raise ValueError("Wrong paired measurements")
    full, work = evaluate_sources(table, np.arange(len(table.y)), ids[:0], seed, "cuda")
    if list(full) != bank["names"]:
        raise ValueError("Unstable column identity")
    refit = torch.stack(list(full.values()), 1)
    _check(refit, read, coeff[-1])
    y = torch.as_tensor(table.y[ids], device=basis.device, dtype=torch.float64)
    other = np.setdiff1d(np.arange(len(table.y)), ids)
    u = torch.as_tensor(table.y[other], device=basis.device, dtype=torch.float64)
    c = bank["values"][0].to(basis.device)
    if c.shape != (len(u), 22):
        raise ValueError("Missing held-out responses")
    rows = {}
    for arm in labels:
        # No reduced-source measurements are needed for these candidates.
        if arm not in MAIN:
            raise ValueError(arm)
        new, w, note = calibrated(read, basis, refit, torch.full_like(c, float("nan")), c, y, u, coeff, arm)
        if (not torch.equal(new.scores[:len(y)], read.scores[:len(y)])
                or arm.startswith("read_") and not torch.equal(new.scores, read.scores)):
            raise ValueError("Input isolation failure")
        rows[arm] = dict(scores=new.scores.cpu(), refit=torch.from_numpy(new.refit), coeff=w.cpu(), work=note["work"],
                         spread=torch.from_numpy(new.disagreement), share=note["folds"][-1]["share"])
    return dict(source=SOURCE, key=key, code=fingerprint(SOURCES), trial=trial, labels=labels, seed=seed,
                ids=torch.from_numpy(ids), original=digest(ids, read.order, read.scores, read.refit, read.disagreement),
                blocks=bank["costs"], refit=work, sizes=bank["sizes"], subsets=bank["subsets"], rows=rows,
                held=c.cpu(), full=refit.cpu())


def _measured(x: dict, arm: str, old: Evidence, basis: torch.Tensor, coeff: torch.Tensor) -> Evidence:
    note = x["rows"][arm]
    weights = note["coeff"].to(basis.device)
    if (not torch.equal(weights[:2], coeff[:2]) or not torch.isfinite(weights).all()
            or weights.min() < 0 or (weights.sum(1)-1).abs().max() > 1.e-10):
        raise ValueError("Changed support coefficients")
    read = Evidence(note["scores"].to(basis.device), old.order, note["refit"].numpy(), note["spread"].numpy(),
                    old.risk, dict(zip(old.weights, weights[-1].tolist())), {})
    k = len(old.order)
    _check(x["full"].to(basis.device), read, weights[-1])
    query = old.scores[k:] if arm.startswith("read_") else basis[k:] @ weights[-1]
    if not (torch.equal(read.scores[:k], old.scores[:k]) and torch.equal(query, read.scores[k:])):
        raise ValueError("Changed support or output-only input")
    return read


# ---- Actual replay only when the new measurement changes the injected coordinates
@torch.no_grad()
def _replay(
    engine: Frozen, table: Table, ids: np.ndarray, old: Evidence, changed: dict,
    original: Prediction, count: int,
) -> dict:
    states = {k: [] for k in ("subset", "write", *changed)}
    writes = {k: Counter() for k in changed}
    confidence = recipe.confidence(table.y[ids], old)
    before, costs = [], Counter()
    for view in views(table, ids, count):
        ctx = engine.encode(view)
        costs.update(stages(ctx.bill))
        start = digest(view.x, view.y, ctx.active, ctx.hidden)
        states["subset"].append(ctx.statistics())
        d, _ = _message(ctx, old, confidence, "proposed")
        before.append([start, digest(d)])
        states["write"].append(ctx.statistics(d))
        for arm, read in changed.items():
            delta, work = _message(ctx, read, confidence, "proposed")
            if not torch.equal(d[:, :len(ids)], delta[:, :len(ids)]):
                raise ValueError("Changed support injection")
            states[arm].append(ctx.statistics(delta))
            writes[arm].update(work)
        if digest(view.x, view.y, ctx.active, ctx.hidden) != start:
            raise ValueError("Mutated view")
        del ctx
    if before != original.diagnostics["trace"] or costs != original.bills["subset"]:
        raise ValueError("View, original displacement or neural bill changed")
    results = {name: _endpoint(values) for name, values in states.items()}
    for name, key in (("subset", "widths0"), ("write", "widths1")):
        pred, sd = results[name]
        np.testing.assert_array_equal(pred, original.means[name])
        np.testing.assert_array_equal(sd, original.diagnostics[key])
    for arm in changed:
        if writes[arm]["matmul"] != original.bills["proposed"]["write"]:
            raise ValueError("Unexpected injection price")
    return {k: results[k] for k in changed}



def mix(p: np.ndarray, width: np.ndarray, off: np.ndarray, sd: np.ndarray, read: Evidence) -> tuple[dict, dict]:
    """Hold each of the two donor weights constant for both recipients."""
    w0, w1 = recipe.weight(sd, read), recipe.weight(width, read)
    values = dict(reader=read.refit, write=p, late=recipe.combine(off, w0, read),
                  fixed=recipe.combine(p, w0, read), matched=recipe.combine(off, w1, read),
                  proposed=recipe.combine(p, w1, read))
    info = dict(sd=width.tolist(), w0=digest(w0), w1=digest(w1), refit=digest(read.refit, read.disagreement),
                a0=float(w0.mean()), a1=float(w1.mean()))
    return values, info


def _bill(x: dict, old: Evidence, arm: str, reference: Prediction) -> tuple[dict, dict]:
    work = Counter(old.costs["omitted"])
    work.update(x["refit"])
    work.update(x["rows"][arm]["work"])
    for group in x["blocks"]:
        work.update(group)
    total = work["matmul"]
    partial = total-x["refit"]["matmul"]-4*len(old.refit)*len(old.weights)
    bills = {}
    for name in BASE[1:]:
        bill = reference.bills[name].copy()
        if arm.startswith("read_") and name == "write":
            pass
        elif name == "write":
            bill["reader"] = partial
        else:
            bill["reader"] = total
        bills[name] = bill
    return bills, dict(work)


@torch.no_grad()
def _predict(
    task: Task, trial: int, protocol: str, table: Table, key: str, raw: dict,
    engine: Frozen | None, path: Path,
) -> None:
    ids, read, basis, coeff = recover(table, key, task, trial)
    archive = destination(FOLDER, task, protocol, str(trial))
    meta, reference = read_result(archive)
    count = requested(task, protocol)
    if (meta["data_sha"] != key or meta["checkpoint"] != CHECKSUM or meta["part"] != str(trial)
            or meta["code_sha"] != fingerprint(FILES) or meta["bank_sha"] != SOURCE or meta["requested"] != count
            or meta["seed"] != raw["seed"] or meta["protocol"] != protocol or meta["task"] != asdict(task)
            or not np.array_equal(ids, reference.ids) or not np.array_equal(raw["ids"].numpy(), ids)
            or raw["original"] != digest(ids, read.order, read.scores, read.refit, read.disagreement)
            or raw["original"] != reference.diagnostics["evidence"]):
        raise ValueError("Different source, task, weight file or support layout")
    for name in BASE:
        if digest(reference.means[name]) != meta["scores_sha"][name]:
            raise ValueError("Corrupt archived prediction")
    off, on = (reference.means[n] for n in ("subset", "write"))
    sd, width = (np.asarray(reference.diagnostics[n]) for n in ("widths0", "widths1"))
    original, _ = mix(on, width, off, sd, read)
    for k, v in original.items():
        np.testing.assert_array_equal(v, reference.means[k])
    results = {name: _measured(raw, name, read, basis, coeff) for name in raw["labels"]}
    changed = {name: value for name, value in results.items() if not name.startswith("read_")}
    actual = _replay(engine, table, ids, read, changed, reference, count) if changed else {}
    means, bills, diagnostics = {}, {}, {}
    for arm, value in results.items():
        p, sigma = actual.get(arm, (on, width))
        scores, notes = mix(p, sigma, off, sd, value)
        prices, work = _bill(raw, read, arm, reference)
        diagnostics[arm] = dict(notes, reader=work, input=digest(value.scores), ordered=digest(ids, read.order))
        for name, v in scores.items():
            means[arm+"_"+name] = v
            bills[arm+"_"+name] = prices[name]
    pred = Prediction(ids, means, bills, reference.features, diagnostics)
    pred.validate(len(table.y), len(table.query), count)
    info = dict(n=len(table.y), q=len(table.query), d=table.x.shape[1], task=asdict(task), requested=count,
                data_sha=key, part=str(trial), protocol=protocol, checkpoint=CHECKSUM, precision="fp32",
                code_sha=raw["code"], seed=raw["seed"], old_sha=file_hash(archive), labels=raw["labels"],
                scores_sha={name: digest(v) for name, v in pred.means.items()})
    write_result(path, info, pred)


# ---- One lock per trial across both view counts
@torch.no_grad()
def main() -> None:
    """Do not access any outcome array in this process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("check", "formal"), required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    labels = modes(args.panel)
    print("modes", labels, flush=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    engine = Frozen() if any(not a.startswith("read_") for a in labels) else None
    failures = 0
    code = fingerprint(SOURCES)
    jobs = schedule([args.panel])[:args.limit]
    for task, trial in (reversed(jobs) if args.reverse else jobs):
        path = result_path(OUT / "observations", task, trial)
        path.parent.mkdir(exist_ok=True, parents=True)
        dest = {name: destination(OUT, task, name, str(trial)) for name in PROTOCOLS}
        with _claim(path.with_suffix(".lock")) as owns:
            if not owns or all(p.exists() for p in dest.values()):
                continue
            start = time.monotonic()
            try:
                table, key = inputs(task)
                if not path.is_file():
                    raw = _recompute(task, trial, table, key, labels)
                    atomic(raw, path)
                raw = torch.load(path, weights_only=True, map_location="cpu")
                if (raw["source"] != SOURCE or raw["key"] != key or raw["code"] != code
                        or raw["trial"] != trial or raw["labels"] != labels):
                    raise ValueError("Invalid bank receipt")
                for protocol, output in dest.items():
                    output.parent.mkdir(exist_ok=True, parents=True)
                    if not output.exists():
                        _predict(task, trial, protocol, table, key, raw, engine, output)
                print("done", task.suite, task.name, task.split, trial, round(time.monotonic()-start, 2), flush=True)
            except Exception:
                traceback.print_exc()
                failures += 1
                if failures >= 2:
                    raise
            torch.cuda.empty_cache()
    if failures:
        raise RuntimeError("Review failed jobs")


if __name__ == "__main__":
    main()
