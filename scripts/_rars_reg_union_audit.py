"""Verify continuous RARS archives before accessing any query outcomes.

    python scripts/_rars_reg_union_audit.py --panel check
    python scripts/_rars_reg_union_audit.py --partial --protocols single

Require exact agreement of rows, all old endpoints, cold bills, evidence
and each primary estimate reconstructed at the two fixed donor weights.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import CHECKSUM, SEEDS, Table, Task, file_hash, inputs, seed_for, tasks
from _rars_reg_reader import Evidence, fuse
from _rars_reg_run import PROTOCOLS, Prediction, destination, fingerprint, read_result, requested
from compare_rars_regression import SOURCES
from predict_rars_continuous import ABLATIONS, ARMS, digest
from report_rars_regression import STAGES, _validate
from study_rars_reg_bank import PANELS, SOURCE, recover
from study_rars_reg_union import FILES, FOLDER, MATCH, history


# ---- Independent cold run accounting
def workload(pred: Prediction, method: str) -> Counter:
    """Find every required fit, decoder and donor. Never divide by the number of ablations."""
    report = pred.diagnostics
    work = Counter()
    if method in ("full", "localized", "subset"):
        return work
    for stage in ("omitted", "calibration"):
        work.update(report["reader"][stage])
    if method not in ("prior", "write") and not method.endswith("_write"):
        work.update(report["reader"]["refit"])
    if method in ("reader", "prior", "late", "previous_late"):
        return work
    if method.startswith("previous"):
        variant = "previous"
    else:
        base = method.removesuffix("_fixed").removesuffix("_write")
        variant = base if base in ABLATIONS else "proposed"
    work.update(report["writes"][variant])
    return work


def _verify_bills(pred: Prediction) -> None:
    direct = pred.bills["subset"]
    extra = direct["icl"] + direct["decoder"]
    for name, bill in pred.bills.items():
        if set(bill).difference(STAGES):
            raise ValueError(("Unknown operation", name))
        if name not in ("reader", "prior") and any(bill[k] != val for k, val in direct.items()):
            raise ValueError(("Changed quarter backbone", name))
        donor = name in ("matched", "fixed", "previous_matched") or name.endswith("_fixed")
        if bill.get("extra_icl", 0) != (extra if donor else 0):
            raise ValueError(("Unbilled donor", name))
        if bill.get("reader", 0) + bill.get("write", 0) != workload(pred, name)["matmul"]:
            raise ValueError(("Measurement cost mismatch", name))


# ---- Equal weights, equal shallow data, equal held-out feature transforms
def _pairs(read: Evidence, pred: Prediction) -> dict:
    info, means = pred.diagnostics, pred.means
    a, b = (np.asarray(info["widths"+k], dtype=np.float64) for k in ("0", "1"))
    if digest(a, b) != info["sd_hash"] or (a < 0).any() or (b < 0).any():
        raise ValueError("Wrong forecast widths")
    w0, w1 = recipe.weight(a, read), recipe.weight(b, read)
    p0, p1 = means["subset"], means["write"]
    late, old = fuse(p0, a, read)
    if any(digest(w) != info[key] or not ((w >= 0.) & (w <= 1.)).all()
           for key, w in (("alpha0", w0), ("alpha1", w1), ("beta0", old))):
        raise ValueError("Changed donor or risk")
    terms = [
        ("late", p0, w0), ("fixed", p1, w0), ("matched", p0, w1), ("proposed", p1, w1),
        ("new_old_fixed", p1, old), ("previous_fixed", means["previous_write"], w0),
    ]
    terms.extend((tag+"_fixed", means[tag+"_write"], w0) for tag in ABLATIONS)
    if not np.array_equal(means["previous_late"], late) or not np.array_equal(means["new_old_fusion"], fuse(p1, b, read)[0]):
        raise ValueError("Wrong old fusion")
    for arm, value, w in terms:
        if not np.array_equal(means[arm], value + w * (read.refit - value)):
            raise ValueError(("Different evidence or per-query weight", arm))
    scale = np.asarray(info["scale"])
    return dict(evidence=info["evidence"], alpha0=info["alpha0"], alpha1=info["alpha1"], beta0=info["beta0"],
                width_sha=info["sd_hash"], w0=w0.mean(), w1=w1.mean(), w_old=old.mean(),
                weight_abs_diff=np.abs(w1-w0).mean(), risk=read.risk, confidence=info["confidence"],
                support_scale=scale[:, 0].mean(), query_scale=scale[:, 1].mean(),
                trace_sha=hashlib.sha256(json.dumps(info["trace"]).encode()).hexdigest())


def _new(
    table: Table, task: Task, trial: int, protocol: str, key: str, old: Prediction, meta: dict, pred: Prediction,
    code: str, ids: np.ndarray, read: Evidence,
) -> dict:
    n, q = len(table.y), len(table.query)
    seed = seed_for(task.name, task.split, trial)
    expected = dict(data_sha=key, part=str(trial), task=asdict(task), protocol=protocol, checkpoint=CHECKSUM,
                    requested=requested(task, protocol), n=n, q=q, k=(n+3)//4, d=table.x.shape[1], seed=seed,
                    code_sha=code, precision="fp32", bank_sha=SOURCE)
    if any(meta[k] != v for k, v in expected.items()) or set(pred.means) != set(ARMS):
        raise ValueError(("Missing arms or changed recipe", task.key))
    if not np.array_equal(ids, pred.ids) or not np.array_equal(ids, old.ids) or old.features != pred.features:
        raise ValueError("Row order, seed or views differ")
    if {name: digest(x) for name, x in pred.means.items()} != meta["scores_sha"]:
        raise ValueError("Mean prediction digest mismatch")
    for name, reference in MATCH.items():
        if not np.array_equal(pred.means[name], old.means[reference]) or pred.bills[name] != old.bills[reference]:
            raise ValueError(("Difference from original frozen recipe", name))
    info = pred.diagnostics
    if (len(info["trace"]) != len(pred.features) or np.shape(info["scale"]) != (meta["views"], 2)
            or any(len(u) != 64 or len(v) != 64 for u, v in info["trace"])):
        raise ValueError("Missing native or injection trace")
    if (digest(ids, read.order, read.scores, read.refit, read.disagreement) != info["evidence"]
            or read.risk != info["risk"] or read.weights != info["coefficients"] or read.costs != info["reader"]
            or recipe.confidence(table.y[ids], read) != info["confidence"]
            or not np.array_equal(read.refit, pred.means["reader"])
            or not np.array_equal(read.scores[len(ids):].numpy(), pred.means["prior"])):
        raise ValueError("Inconsistent shallow readout")
    _verify_bills(pred)
    return _pairs(read, pred)


def _register(
    path: Path, task: Task, proto: str, part: str, meta: dict, archive: Path | None, **details: object,
) -> dict:
    return dict(suite=task.suite, name=task.name, split=task.split, protocol=proto, part=part,
                data_sha=meta["data_sha"], support_sha=meta["support_sha"], sha256=file_hash(path),
                previous_sha=file_hash(archive) if archive else "", views=meta["views"], n=meta["n"], q=meta["q"],
                k=meta["k"], seed=meta.get("seed"), **details)


# ---- Only after this function succeeds can the separate report read outcomes
def audit(panel: str, protocols: list[str], partial: bool = False) -> tuple[list[Task], list[dict], dict]:
    """Verify all old and new artifacts without selection on losses or observed outcomes."""
    if not protocols or len(protocols) != len(set(protocols)):
        raise ValueError("Missing or duplicate protocols")
    torch.set_num_threads(2)
    jobs = [task for suite in PANELS[panel] for task in tasks(suite)]
    expected = dict(reference=fingerprint(("run_rars_reference.py",)), previous=fingerprint(SOURCES),
                    current=fingerprint(FILES), backbone=fingerprint(()))
    if expected["previous"] != SOURCE:
        raise ValueError("Shallow sources changed")
    registry, configs, env = [], {}, {}
    for index, task in enumerate(jobs):
        if index % 50 == 0:
            print("verifying", index, "of", len(jobs), flush=True)
        paths = {(proto, i): destination(FOLDER, task, proto, str(i)) for i in SEEDS for proto in protocols}
        if partial and not any(path.is_file() for path in paths.values()):
            continue
        table, key = inputs(task)
        for proto in protocols:
            if partial and not any(paths[proto, i].is_file() for i in SEEDS):
                continue
            source = history(task, proto, "reference")
            ref, original = read_result(source)
            _validate(table, task, proto, "reference", key, ref, original)
            _check_previous("reference", ref, expected, configs, env)
            registry.append(_register(source, task, proto, "reference", ref, None))
        for trial in SEEDS:
            if partial and not any(paths[proto, trial].is_file() for proto in protocols):
                continue
            ids, read, _, _ = recover(table, key, task, trial, "cpu")
            for proto in protocols:
                path = paths[proto, trial]
                if partial and not path.is_file():
                    continue
                earlier = history(task, proto, str(trial))
                past, old = read_result(earlier)
                _validate(table, task, proto, str(trial), key, past, old)
                _check_previous("previous", past, expected, configs, env)
                meta, pred = read_result(path)
                if meta["versions"] != env["versions"]:
                    raise ValueError("Different execution environment")
                details = _new(table, task, trial, proto, key, old, meta, pred, expected["current"], ids, read)
                registry.append(_register(path, task, proto, str(trial), meta, earlier, **details))
    if not registry or not partial and len(registry) != len(jobs) * len(protocols) * 4:
        raise ValueError("Missing trial, split or full reference")
    manifest = dict(protocols=protocols, splits=len(jobs), trials=SEEDS, files=len(registry), code=expected,
                    checkpoint=CHECKSUM, panel=panel, configs=configs, environment=env["versions"])
    return jobs, registry, manifest


def _check_previous(kind: str, meta: dict, expected: dict, configs: dict, env: dict) -> None:
    if meta["code"] != expected[kind] or meta["backbone"] != expected["backbone"]:
        raise ValueError(("Earlier implementation drift", kind))
    if meta["config"] != configs.setdefault(kind, meta["config"]):
        raise ValueError("Mixed experiment configurations")
    if meta["environment"] != env.setdefault("versions", meta["environment"]):
        raise ValueError("Mixed environments")


def main() -> None:
    """Run a label-blind check on the server. A partial audit never releases outcomes."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", choices=("formal", "check"), default="formal")
    p.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    _, registry, _ = audit(args.panel, args.protocols, args.partial)
    print("verified", len(registry), flush=True)


if __name__ == "__main__":
    main()
