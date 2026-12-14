"""Bind nested regression dose archives to the official primary study before scoring.

    python scripts/_rars_reg_access_audit.py --partial

Sealed predictions are checked independently against the raw quarter, previous
reader, every donor, and the three nested measurement banks. No outcomes.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import CHECKSUM, SEEDS, Table, Task, file_hash, inputs, seed_for, tasks
from _rars_reg_run import PROTOCOLS, Prediction, destination, fingerprint, read_result, requested
from predict_rars_continuous import digest
from study_rars_reg_access import ACCESS, ACCESS_SOURCES
from study_rars_reg_bank import PANELS
from study_rars_reg_banks import SOURCE, recover
from study_rars_reg_union import FILES, FOLDER as PRIMARY
from study_rars_reg_union_access import ARMS, FOLDER, IDENTITY, bill


# ---- Reconstruct all diagonal arms and all off-diagonal combinations
def _replay(
    table: Table, pred: Prediction, reads: dict, cert: dict,
) -> dict:
    notes, means = pred.diagnostics, pred.means
    widths = np.asarray(notes["widths"])
    if digest(widths) != notes["width_sha"] or (widths < 0.).any():
        raise ValueError("Wrong native widths")
    checks = {}
    for o in ACCESS:
        tag = f"p{o}_"
        read, record = reads[o], notes["doses"][str(o)]
        if any(record[key] != v for key, v in cert[o].items()):
            raise ValueError("Inconsistent fold or shallow estimate")
        if (len(record["trace"]) != len(pred.features) or any(len(v) != 64 for v in record["trace"])
                or record["confidence"] != recipe.confidence(table.y[pred.ids], read)):
            raise ValueError("Missing view trace or wrong confidence")
        sd = np.asarray(record["widths"])
        a, b = recipe.weight(widths, read), recipe.weight(sd, read)
        if ((sd < 0.).any() or digest(sd) != record["width_sha"]
                or digest(a) != record["alpha0"] or digest(b) != record["alpha1"]):
            raise ValueError("Different donors")
        if (not np.array_equal(means[tag+"reader"], read.refit)
                or not np.array_equal(means[tag+"prior"], read.scores[len(pred.ids):].cpu().numpy())):
            raise ValueError("Reader drift")
        pairs = [(tag+"late", "subset", a), (tag+"matched", "subset", b), (tag+"proposed", tag+"write", b)]
        for w in ACCESS:
            pairs.append((tag+"fixed" if o == w else f"w{w}_o{o}", f"p{w}_write", a))
        for key, base, alpha in pairs:
            if not np.array_equal(means[key], recipe.combine(means[base], alpha, read)):
                raise ValueError(("Output-side intervention", key))
        for name in ("visible", "visible_sha", "evidence", "alpha0", "alpha1", "confidence", "risk"):
            checks[tag+name] = record[name]
    for name, cost in pred.bills.items():
        if cost != bill(pred.bills["subset"], notes, name):
            raise ValueError(("Cold bill changed", name))
    return checks


def _bind(
    task: Task, trial: int, proto: str, code: str, primary: str, key: str, table: Table,
    ids: np.ndarray, reads: dict, cert: dict, partial: bool,
) -> dict:
    path = destination(FOLDER, task, proto, str(trial))
    meta, pred = read_result(path)
    seed = seed_for(task.name, task.split, trial)
    expected = dict(data_sha=key, task=asdict(task), part=str(trial), protocol=proto, checkpoint=CHECKSUM,
                    requested=requested(task, proto), n=len(table.y), k=(len(table.y)+3)//4, q=len(table.query),
                    d=table.x.shape[1], seed=seed, code_sha=code, precision="fp32", bank_sha=SOURCE)
    if (any(meta[k] != v for k, v in expected.items()) or set(pred.means) != set(ARMS)
            or not np.array_equal(ids, pred.ids) or meta["scores_sha"] != {k: digest(v) for k, v in pred.means.items()}):
        raise ValueError(("Different experiment", path))
    target = destination(PRIMARY, task, proto, str(trial))
    partner = ""
    if not partial or target.exists():
        partner = file_hash(target)
        main, other = read_result(target)
        if (main["code_sha"] != primary or main["data_sha"] != key or main["versions"] != meta["versions"]
                or main["seed"] != seed or not np.array_equal(pred.ids, other.ids) or other.features != pred.features
                or pred.diagnostics["views"] != [row[0] for row in other.diagnostics["trace"]]
                or not np.array_equal(pred.means["subset"], other.means["subset"])
                or pred.bills["subset"] != other.bills["subset"]
                or pred.diagnostics["widths"] != other.diagnostics["widths0"]):
            raise ValueError(("Native views or scores differ", path))
    details = _replay(table, pred, reads, cert)
    return dict(suite=task.suite, name=task.name, split=task.split, protocol=proto, part=str(trial),
                sha256=file_hash(path), main_sha=partner, support_sha=meta["support_sha"], data_sha=key,
                n=len(table.y), q=len(table.query), k=len(ids), seed=seed, views=len(pred.features), **details)


# ---- Verify coverage separately for both native-view protocols
def audit(protocols: list[str], partial: bool = False) -> tuple[list[Task], list[dict], dict]:
    """Refuse incomplete or non-identical comparisons before accessing outcomes."""
    torch.set_num_threads(2)
    if not protocols or len(set(protocols)) != len(protocols) or fingerprint(ACCESS_SOURCES) != SOURCE:
        raise ValueError("Missing protocol or changed access source")
    jobs = [t for suite in PANELS["formal"] for t in tasks(suite)]
    code, primary = fingerprint(IDENTITY), fingerprint(FILES)
    registry = []
    for j, task in enumerate(jobs):
        if j % 50 == 0:
            print("verifying", j, "of", len(jobs), flush=True)
        plan = [(i, proto) for i in SEEDS for proto in protocols
                if not partial or destination(FOLDER, task, proto, str(i)).is_file()]
        if not plan:
            continue
        table, key = inputs(task)
        for trial in SEEDS:
            if not any(i == trial for i, _ in plan):
                continue
            ids, reads, cert = recover(table, key, task, trial)
            for i, protocol in plan:
                if i == trial:
                    registry.append(_bind(task, trial, protocol, code, primary, key, table, ids, reads, cert, partial))
    if not registry or not partial and (len(jobs) != 490 or len(registry) != 1470*len(protocols)):
        raise ValueError("Missing protocol, trial or split")
    manifest = dict(protocols=protocols, splits=len(jobs), trials=SEEDS, files=len(registry), code=code,
                    primary=primary, checkpoint=CHECKSUM, reader=SOURCE)
    return jobs, registry, manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    args = parser.parse_args()
    _, receipts, _ = audit(args.protocols, args.partial)
    print("verified", len(receipts), flush=True)
