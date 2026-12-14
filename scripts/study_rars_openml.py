"""Run the sealed, supplementary OpenML transfer checks on A800.

    bash scripts/run_rars_unified.sh opm01 4 4 1 study_rars_openml.py \
        --scan uj_transfer_scan --out openml_probe

No test metrics. The original split generator uses classification labels only
for stratification. The scorers run separately after all predictions are sealed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import lru_cache
import json
import os
from pathlib import Path
import time
import traceback
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import _rars_reg_data as reg
import _rars_rei_recipe as recipe
from _rars_reg_model import Frozen, select_rows, stages, views
from _rars_reg_reader import evidence
from _rars_reg_run import _claim, fingerprint
from _rars_value_selection import select
from _rars_value_write import prior
from _selective_flop_context import Context, Table as ClassTable
from audit_rars_openml import Source, sealed
from compare_selective_paper import _bounded, bench
import predict_rars as discrete
from predict_rars_continuous import digest, infer
from study_rars_joint import _views
from study_rars_reg_bank import ROOT
from study_rars_value import phase


CODE = (
    "audit_rars_openml.py", "study_rars_openml.py", "predict_rars.py", "predict_rars_continuous.py",
    "_rars_unified.py", "_rars_rei_recipe.py", "_rars_reg_reader.py", "_rars_reg_sources.py",
    "_rars_reg_kernels.py", "_rars_value_selection.py", "_rars_value_read.py", "_rars_value_fit.py",
    "_rars_value_write.py", "_rars_compact_score.py", "study_rars_compact.py", "_rars_shells.py",
    "_rars_frame_write.py", "_rars_kernel_rei.py", "_rars_evidence_transform.py", "_selective_flop_context.py",
)
CLASS = ("full", "raw", "prior", "direct", "write", "late", "proposed", "isometric")
REAL = ("full", "subset", "reader", "write", "late", "fixed", "matched", "proposed", "isometric", "isometric_fixed")


# ---- The sole data preparation boundary. There is no query label in the returned tuple.
def split(source: Source, index: int) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce eval_clf.iter_val and return just the two ordered index sets."""
    if source.kind != "clf" or index not in range(source.shots):
        raise ValueError("Invalid classification split")
    y = pd.read_parquet(source.path, columns=[reg.TARGET])[reg.TARGET].astype(str).to_numpy()
    seed = bench._seed(source.name, index)
    tr, te = bench._split(len(y), y, min(2048, int(round(len(y)*2/3))), seed)
    te = bench._subsample(te, y, 10_000, seed)
    if len(y) != source.rows or not np.array_equal(np.sort(np.r_[tr, te]), np.arange(len(y))):
        raise ValueError("The val release must fit within the original test cap")
    return tr, te


def inputs(source: Source, index: int) -> tuple[tuple, str, str]:
    """Make only a training table, unlabeled queries and identity available to the predictor."""
    if source.kind == "reg":
        if index:
            raise ValueError("Only one original regression split")
        table, key = reg.inputs(source.reg_task)
        return (table,), key, source.reg_task.split
    tr, te = split(source, index)
    frame = pd.read_parquet(source.path)
    y = frame.pop(reg.TARGET).iloc[tr].astype(str).to_numpy()
    key = digest(np.array([source.did, index]), tr, te)
    return (frame.iloc[tr], y, frame.iloc[te]), key, str(index)


def location(folder: Path, source: Source, index: int) -> Path:
    """Use one archive for all three samples of one split."""
    return folder / f"{source.kind}_{source.did}_{index}.npz"


def _identity(ids: np.ndarray, n: int) -> str:
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) != (n+3)//4
            or not (np.diff(ids) > 0).all() or ids[0] < 0 or ids[-1] >= n):
        raise ValueError("Invalid support IDs or budget")
    return reg.digest_ids(ids)


# ---- Use the exact discrete calibration, hold all inputs fixed, bill each method separately
def _class_draw(table: ClassTable, mapping: Tensor, labels: Tensor, seed: int) -> tuple[dict, dict]:
    x, query, c = table.x.float(), table.query.float(), table.c
    chosen = select(x, labels, seed)
    ids = chosen.ids
    row_ids = ids.cpu().numpy()
    support = _identity(row_ids, len(x))
    if not torch.equal(table.y.long(), mapping[labels]) or c > 10:
        raise ValueError("Different class encoding")
    phases = {}
    meter = discrete.Work()
    with patch.object(discrete, "Work", return_value=meter), phase(phases, "reading"):
        read, order = discrete._compact(x, labels, query, c, ids, seed, "union", True)
    if meter.boost.fits != 5 or meter.extra.fits != 5:
        raise ValueError("Incomplete measurement ledger")
    k = len(ids)
    direct = read.logits[k:]
    key = digest(read.logits, read.parts, order)
    ctx = Context(table, ids)
    before = digest(ids, mapping, ctx.active, ctx.hidden)
    raw = ctx.evaluate()
    if raw.key != support or raw.k != k:
        raise ValueError("Different raw support")
    offset = prior(table.y, table.y[ids], c)
    scores = dict(raw=raw.logits[:, mapping], prior=(raw.logits+offset)[:, mapping], direct=direct)
    selection = chosen.matrix
    neural = sum(raw.cost.values())
    read_bill = selection+phases["reading"]["matmul"]
    bills = dict(raw=selection+neural, prior=selection+neural, direct=read_bill, late=read_bill+neural)
    scores["late"] = scores["prior"].lerp(direct, recipe.CLASS_WEIGHT)
    writes = {}
    for arm in ("proposed", "isometric"):
        with phase(phases, arm):
            field = recipe.categorical(labels, labels[ids], read, order)
            delta = recipe.update(ctx.hidden[0], field, arm)[None]
        response = ctx.evaluate(delta)
        if response.key != support or response.k != k or response.cost != raw.cost:
            raise ValueError("Changed support or neural cost")
        updated = (response.logits+offset)[:, mapping]
        scores[arm] = updated.lerp(direct, recipe.CLASS_WEIGHT)
        bills[arm] = bills["late"]+phases[arm]["matmul"]
        writes[arm] = digest(delta)
        if arm == "proposed":
            scores["write"], bills["write"] = updated, bills[arm]
    if key != digest(read.logits, read.parts, order) or before != digest(ids, mapping, ctx.active, ctx.hidden):
        raise ValueError("A shared tensor changed")
    for left, right in (("prior", "late"), ("write", "proposed")):
        if not torch.equal(scores[left].lerp(scores["direct"], .60), scores[right]):
            raise ValueError("Unequal endpoint fusion")
    probabilities = {name: v.softmax(1).cpu().numpy() for name, v in scores.items()}
    meta = dict(support=support, evidence=key, view=before, writes=writes, weight=.6, neural=neural,
                selection=selection, work=asdict(meter), phases=phases, bills=bills)
    return dict(probabilities, ids=row_ids), meta


@torch.no_grad()
def classify(
    x: pd.DataFrame, y: np.ndarray, query: pd.DataFrame, seeds: tuple[int, ...],
) -> tuple[np.ndarray, int, list, dict]:
    """Execute the one-digit frozen classifier for every split of the existing project suite."""
    classes, codes = np.unique(y, return_inverse=True)
    if not 2 <= len(classes) <= 10 or (len(y)+3)//4 < max(len(classes), 4):
        raise ValueError("Known class cover is infeasible at K")
    with _bounded():
        (table, mapping), = _views(x, y, query, classes)
        labels = torch.as_tensor(codes, device=table.x.device, dtype=torch.long)
        dense = Context(table, torch.arange(len(y), device=labels.device)).evaluate()
        full = dense.logits[:, mapping].softmax(1).cpu().numpy()
        rows = [_class_draw(table, mapping, labels, seed) for seed in seeds]
    info = dict(classes=classes.tolist(), n=len(y), q=len(query), d=len(x.columns))
    return full, sum(dense.cost.values()), rows, info


# ---- Existing one-view continuous routine with two matched weight donors
@lru_cache(maxsize=1)
def _frozen() -> Frozen:
    return Frozen()


@torch.no_grad()
def regress(table: reg.Table, seeds: tuple[int, ...]) -> tuple[np.ndarray, int, list, dict]:
    """Reuse the audited regression branches, including both weight donors."""
    engine = _frozen()
    n = len(table.y)
    view, = views(table, np.arange(n), 1)
    full = engine.encode(view)
    endpoint, matrix = full.predict(), sum(stages(full.bill).values())
    del full, view
    rows = []
    for seed in seeds:
        ids = select_rows(table.y, (n+3)//4, seed)
        support = _identity(ids, n)
        read = evidence(table, ids, seed)
        trial = infer(engine, table, ids, read, 1, paired=True)
        info = trial.diagnostics
        values = {k: trial.means[k] for k in REAL if k != "full"}
        values["ids"] = ids
        costs = {k: sum(trial.bills[k].values()) for k in REAL if k != "full"}
        work = {stage: item for stage, item in info["reader"].items() if stage in ("omitted", "refit", "calibration")}
        meta = dict(support=support, evidence=info["evidence"], view=info["trace"][0][0], bills=costs,
                    work=work, alpha0=info["alpha0"], alpha1=info["alpha1"], writes=info["writes"])
        rows.append((values, meta))
    return endpoint, matrix, rows, dict(n=n, q=len(table.query), d=table.x.shape[1])


# ---- One atomic prediction file, no outcomes and no mixing partial trials
def validate(data: dict, source: Source, code: str, key: str, label: str) -> dict:
    """Verify the full three-sample block, neural identities and the matrix ledger."""
    info = json.loads(str(data["meta"]))
    if (info["code"] != code or info["input"] != key or info["source"] != asdict(source)
            or info["label"] != label or info["n"]+info["q"] != source.rows or info["full"] <= 0):
        raise ValueError("Different protocol or input")
    arms = CLASS if source.kind == "clf" else REAL
    outputs = set(arms)-{"full"}
    q = info["q"]
    shape = (q, len(info["classes"])) if source.kind == "clf" else (q,)
    expected = {"full", "meta"}
    for trial, details in zip(reg.SEEDS, info["draws"], strict=True):
        stem = f"t{trial}_"
        if (set(details["bills"]) != outputs or min(details["bills"].values()) <= 0
                or details["trial"] != trial or details["seed"] != reg.seed_for(source.name, label, trial)
                or details["support"] != _identity(data[stem+"ids"], info["n"])
                or not all(len(details[k]) == 64 for k in ("evidence", "view", "support"))):
            raise ValueError("Incomplete paired identity")
        if source.kind == "clf":
            if details["weight"] != recipe.CLASS_WEIGHT:
                raise ValueError("Wrong fixed weight")
        elif any(len(details[k]) != 64 for k in ("alpha0", "alpha1")):
            raise ValueError("Missing weight donors")
        expected.update(stem+k for k in outputs | {"ids"})
    if set(data) != expected or set(info["hashes"]) != expected-{"meta"}:
        raise ValueError("Incomplete prediction set")
    for name, receipt in info["hashes"].items():
        x = data[name]
        if digest(x) != receipt or not np.isfinite(x).all():
            raise ValueError("Prediction digest or finiteness failed")
        if name.endswith("_ids"):
            continue
        if x.shape != shape:
            raise ValueError("Invalid prediction dimensions")
        if x.ndim == 2 and ((x < 0).any() or not np.allclose(x.sum(axis=1), 1., atol=1.e-6, rtol=0.)):
            raise ValueError("Invalid probabilities")
    return info


def _run(source: Source, index: int, code: str, path: Path) -> None:
    batch, key, label = inputs(source, index)
    seeds = tuple(reg.seed_for(source.name, label, trial) for trial in reg.SEEDS)
    run = classify if source.kind == "clf" else regress
    full, matrix, rows, summary = run(*batch, seeds)
    data, trials = {"full": full}, []
    for (arrays, info), trial, seed in zip(rows, reg.SEEDS, seeds, strict=True):
        trials.append(dict(**info, trial=trial, seed=seed))
        data.update({f"t{trial}_{k}": np.asarray(v) for k, v in arrays.items()})
    hashes = {k: digest(v) for k, v in data.items()}
    meta = dict(**summary, source=asdict(source), input=key, code=code, label=label, draws=trials,
                full=matrix, hashes=hashes)
    data["meta"] = np.array(json.dumps(meta, allow_nan=False, sort_keys=True))
    validate(data, source, code, key, label)
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    with tmp.open("xb") as fp:
        np.savez(fp, **data)
    os.link(tmp, path)
    tmp.unlink()


def main() -> None:
    """Process the sealed inventory with a per-split lock, never skip an error silently."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not (args.scan.isidentifier() and args.out.isidentifier()):
        raise ValueError("Use named experiment folders")
    torch.set_num_threads(2)
    _, items = sealed(ROOT / args.scan)
    code = fingerprint(CODE)
    folder = ROOT / args.out
    folder.mkdir(exist_ok=True)
    jobs = [(s, i) for s in items for i in range(s.shots)]
    jobs.sort(key=lambda z: -z[0].rows*z[0].d)
    if args.pilot:
        jobs = [next(pair for pair in jobs if pair[0].kind == kind) for kind in ("clf", "reg")]
        jobs.append(min([(s, 0) for s in items if s.kind == "clf"], key=lambda z: z[0].rows))
    failures = 0
    for source, index in jobs:
        path = location(folder, source, index)
        if path.exists():
            continue
        with _claim(path.with_suffix(".lock")) as owned:
            if not owned or path.exists():
                continue
            print("begin", source.kind, source.did, index, flush=True)
            start = time.monotonic()
            try:
                _run(source, index, code, path)
                print("done", source.kind, source.did, index, round(time.monotonic()-start, 2), flush=True)
            except Exception:
                traceback.print_exc()
                failures += 1
                if failures >= 2:
                    break
            torch.cuda.empty_cache()
    if failures:
        raise RuntimeError(("Review prediction failures", failures))


if __name__ == "__main__":
    main()
