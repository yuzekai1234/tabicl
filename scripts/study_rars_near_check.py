"""Verify one localized observation alongside the original frozen regression reader on A800.

    bash scripts/run_rars_unified.sh unrc1 4 4 1 study_rars_near_check.py --panel check
    python scripts/report_rars_near_check.py --panel check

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
from _rars_reg_reader import Evidence, _combine
from _rars_reg_run import Prediction, _claim, destination, fingerprint, read_result, requested, write_result
from _rars_reg_sources import evaluate_sources
from predict_rars_continuous import _endpoint, _message, digest
from _rars_neighborhood import MAIN
from study_rars_reg_neighborhood import _read
from study_rars_reg_confirm import mix
from study_rars_value import phase
from study_rars_refit_cache import _check
from study_rars_reg_bank import ROOT, SOURCE, atomic, recover, result_path, schedule, selection
from study_rars_reg_union import FILES, FOLDER


OUT = ROOT / "reg_near"
PRIMARY = "smooth"
PROTOCOLS = ("single", "paper")
DEV_FILES = ("_rars_neighborhood.py", "study_rars_neighborhood.py", "study_rars_reg_neighborhood.py",
             "report_rars_neighborhood.py", "report_rars_signal_trials.py")
SOURCES = (*FILES, *DEV_FILES, "study_rars_reg_confirm.py", "study_rars_refit_cache.py", "study_rars_near_check.py")
BASE = ("subset", "reader", "write", "late", "fixed", "matched", "proposed")


# ---- Check the exact development decisions
def promoted(decisions: dict) -> str:
    """Return the first reader that clears both view-count gates."""
    for label in MAIN:
        if all(decisions["all"]["rnear"+v]["vs_locked/"+label] for v in ("1", "2")):
            return label
    raise ValueError("No promoted reader")


def modes(panel: str) -> tuple[str, ...]:
    """Reject changes to previously measured decisions and all underlying summaries."""
    for folder in (ROOT / "uj_near", ROOT / "uj_near_repeat"):
        manifest = json.loads((folder / "manifest.json").read_text())
        if (manifest["code"] != fingerprint(DEV_FILES)
                or any(file_hash(folder / k) != v for k, v in manifest["files"].items())):
            raise ValueError("Revised development panel")
        if not manifest["decisions"]["all"]["rnear1"]["vs_locked/"+PRIMARY]:
            raise ValueError("Failed original gate")
    if promoted(manifest["decisions"]) != PRIMARY:
        raise ValueError("Priority changed")
    if panel == "formal":
        folder = OUT / "check_report"
        gate = json.loads((folder / "manifest.json").read_text())
        if (not gate["advance"] or gate["primary"] != PRIMARY or gate["worker"] != fingerprint(SOURCES)
                or any(file_hash(folder / k) != v for k, v in gate["artifacts"].items())):
            raise ValueError("Failed fixed validation gate")
    elif panel != "check":
        raise ValueError(panel)
    return (PRIMARY,)


# ---- Isolated measurement and exact fold-wise recombination
def recombine(
    old: Evidence, basis: torch.Tensor, full: torch.Tensor, y: torch.Tensor, costs: dict,
) -> Evidence:
    """The support path is computed independently of the all-row refit."""
    if basis.size(1) != 23 or full.shape != (len(basis)-len(y), 23) or len(y) != len(old.order):
        raise ValueError("Different responses")
    with phase(costs, "calibration"):
        scores, w = _combine(basis, y, old.order)
        risk = (scores[:len(y)]-y).square().mean().sqrt()
    with phase(costs, "predict"):
        mean = full @ w
        spread = ((full-mean[:, None]).square() @ w).sqrt()
    names = [*old.weights, PRIMARY]
    return Evidence(scores, old.order, mean.cpu().numpy(), spread.cpu().numpy(), float(risk),
                    dict(zip(names, w.tolist(), strict=True)), {})


def _recompute(task: Task, trial: int, table: Table, key: str, labels: tuple[str, ...]) -> dict:
    ids, read, basis, coeff = recover(table, key, task, trial)
    hold, seed = selection(table, task, trial)
    if not np.array_equal(ids, hold) or labels != (PRIMARY,):
        raise ValueError("Wrong support or candidate")
    n = np.arange(len(table.y))
    omitted = np.setdiff1d(n, ids)
    all_rows, refit = evaluate_sources(table, n, ids[:0], seed, "cuda")
    if list(all_rows) != list(read.weights):
        raise ValueError("Unstable source order")
    full = torch.stack(list(all_rows.values()), 1)
    _check(full, read, coeff[-1])
    costs, columns = {}, []
    for name, fit, dest in (("omitted", omitted, ids), ("all", n, ids[:0])):
        receipt = {}
        # Use the development calculation verbatim. The other controls consume no data from recipients.
        columns.append(_read(table, fit, dest, seed, basis.device, receipt)[PRIMARY])
        costs[name] = {k: receipt[k] for k in ("design", "metric", "transform", PRIMARY)}
    y = torch.tensor(table.y[ids], dtype=torch.float64, device=basis.device)
    measurements = torch.cat((basis, columns[0][:, None]), 1)
    complete = torch.cat((full, columns[1][:, None]), 1)
    fresh = recombine(read, measurements, complete, y, costs)
    return dict(source=SOURCE, key=key, code=fingerprint(SOURCES), trial=trial, labels=labels, seed=seed,
                ids=torch.from_numpy(ids), original=digest(ids, read.order, read.scores, read.refit, read.disagreement),
                before=basis.size(1), refit=refit, costs=costs, y=y.cpu(), extra=columns[0].cpu(), full=complete.cpu(),
                updated=digest(fresh.scores, fresh.order, fresh.refit, fresh.disagreement), risk=fresh.risk,
                weights=fresh.weights)


def _measured(data: dict, old: Evidence, basis: torch.Tensor, coeff: torch.Tensor) -> Evidence:
    full = data["full"].to(basis.device)
    _check(full[:, :-1].contiguous(), old, coeff[-1])
    z = torch.cat((basis, data["extra"].to(basis.device)[:, None]), 1)
    work = {}
    read = recombine(old, z, full, data["y"].to(basis.device), work)
    if (read.risk != data["risk"] or read.weights != data["weights"] or data["before"] != 22
            or any(work[k] != data["costs"][k] for k in work)
            or digest(read.scores, read.order, read.refit, read.disagreement) != data["updated"]):
        raise ValueError("Different recombination")
    return read


def _replay(
    engine: Frozen, table: Table, ids: np.ndarray, old: Evidence, changed: dict,
    original: Prediction, count: int,
) -> dict:
    states = {k: [] for k in ("subset", "write", *changed)}
    writes = {k: Counter() for k in changed}
    confidence = recipe.confidence(table.y[ids], old)
    updated = {k: recipe.confidence(table.y[ids], r) for k, r in changed.items()}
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
            delta, work = _message(ctx, read, updated[arm], "proposed")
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



def _bill(data: dict, old: Evidence, reference: Prediction) -> tuple[dict, dict]:
    """Cold run. Retain repeated metric work as a separately identifiable conservative charge."""
    costs = data["costs"]
    work = Counter(old.costs["omitted"])
    for part in (costs["calibration"], *costs["omitted"].values()):
        work.update(part)
    partial = work["matmul"]
    for part in (data["refit"], costs["predict"], *costs["all"].values()):
        work.update(part)
    bills = {key: dict(reference.bills[key], reader=partial if key == "write" else work["matmul"])
             for key in BASE[1:]}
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
    results = {PRIMARY: _measured(raw, read, basis, coeff)}
    actual = _replay(engine, table, ids, read, results, reference, count)
    means, bills, diagnostics = {}, {}, {}
    for arm, value in results.items():
        p, sigma = actual[arm]
        scores, notes = mix(p, sigma, off, sd, value)
        prices, work = _bill(raw, read, reference)
        # Isolate a change to one input/output branch with no retuning.
        scores["old_input"] = recipe.combine(on, recipe.weight(sd, value), value)
        scores["old_output"] = recipe.combine(p, recipe.weight(sd, read), read)
        for name in ("old_input", "old_output"):
            prices[name] = dict(prices["fixed"], reader=prices["fixed"]["reader"]
                                +read.costs["calibration"]["matmul"]+4*len(read.refit)*len(read.weights))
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
    engine = Frozen()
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
