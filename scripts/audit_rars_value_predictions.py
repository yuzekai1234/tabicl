"""Frozen prediction audit on A800, run after the required immutable split files exist.

    python scripts/audit_rars_value_predictions.py 0 1
    python scripts/audit_rars_value_predictions.py 0 1 --access

No classifier is fit. The projections use the geometry of a completed block of
predictions to diagnose possible reweighting; they are not a deployable model,
do not use outcomes, and must never enter benchmark selection or scoring tables
as a competitor. Coded tasks are excluded from this linear diagnostic.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
import traceback
import warnings

import numpy as np
import torch
from torch import Tensor

from compare_selective_paper import bench, scale
from study_rars_joint import ARENA, TALENT
from study_rars_value import BASE, fingerprint, manifest

KEYS = ("acc", "auc", "logloss")


# ---- Unlabeled projections, exact paired rows
def _center(x: Tensor) -> Tensor:
    return x.double() - x.double().mean(1, keepdim=True)


def projections(scores: dict, gram: list) -> tuple[dict, dict]:
    """Orthogonal projection onto the directions of changing weight and changing temperature."""
    prior, write, direct = [_center(scores[k]) for k in ("prior", "write", "direct")]
    delta, direction = write - prior, direct - prior
    v = torch.stack([x.flatten() for x in (delta, direction, prior)])
    moment = (v @ v.T) / prior.numel()
    if not np.allclose(moment.cpu().numpy(), gram, rtol=2.e-9, atol=1.e-12):
        raise ValueError("Stored Gram differs")
    beta = moment[0, 1] / moment[1, 1].clamp_min(1.e-30)
    coef = torch.linalg.pinv(moment[1:, 1:], hermitian=True) @ moment[1:, 0]
    a = beta * direction
    b = coef[0] * direction + coef[1] * prior
    baseline, final = scores["late"].double(), scores["proposed"].double()
    if not torch.allclose(final - baseline, .4 * (scores["write"].double() - scores["prior"].double()),
                          rtol=1.e-5, atol=1.e-5):
        raise ValueError("Unequal late coefficients")
    out = {}
    stats = {"weight_fit": .60 + .4 * float(beta), "temp_base": float(coef[1])}
    for name, shift in (("weight", a), ("span", b)):
        ratio = shift.square().sum() / delta.square().sum().clamp_min(1.e-30)
        stats[name + "_fraction"] = float(ratio)
        out[name] = baseline + .4 * shift
        out[name + "_remainder"] = final - .4 * shift
    return out, stats


def _ablation(idx: int, trial: int, y: Tensor, data: dict, reports: dict, ids: Tensor, order: Tensor) -> None:
    from _rars_value_access import fold_indices, scopes
    for tag, scope in scopes(ids, len(y), data["seed"]).items():
        pos = torch.searchsorted(scope, ids)
        records = reports["scopes"][tag]
        if not torch.equal(scope[pos], ids) or records["scope"] != fingerprint(scope):
            raise ValueError(("Changed scope", idx, trial, tag))
        for i, (fit, cal, recv, _) in enumerate(fold_indices(pos, order, len(scope))):
            code = fingerprint(fit, pos[cal], pos[recv])
            if records["splits"][i]["partitions"] != code:
                raise ValueError("Partition fingerprint changed")
        if records["evidence"] != fingerprint(data[tag]["z"], data[tag]["m"]):
            raise ValueError("Changed receiver scores")
        if records["output"] != fingerprint(data[tag]["out"]):
            raise ValueError("Changed late scores")


# ---- Outcomes enter only here
def _metrics(prob: np.ndarray, actual: np.ndarray, classes: np.ndarray) -> dict:
    if not len(actual):
        return dict(acc=None, auc=None, logloss=None)
    result = bench.metrics(actual, classes, prob, classes)
    return {k: float(v) if np.isfinite(v) else None for k, v in result.items()}


def _tally(p: np.ndarray, q: np.ndarray, target: np.ndarray, classes: np.ndarray) -> dict:
    y = np.searchsorted(classes, target)
    old, new = np.argmax(p, 1), np.argmax(q, 1)
    a, b = old == y, new == y
    return dict(changed=int((old != new).sum()), fixed=int((~a & b).sum()), broken=int((a & ~b).sum()),
                mean_tv=float(.5*np.abs(p-q).sum(1).mean()),
                mean_true_p_delta=float((q[np.arange(len(y)), y]-p[np.arange(len(y)), y]).mean()))


def audit(i: int, task: dict, j: int, access: bool) -> list[dict]:
    """Verify the stored votes and recompute on the unseen-input subset with no refitting."""
    suite, name = task["suite"], task["dataset"]
    bench.BENCH = ARENA if suite == "tabarena" else str(TALENT.parent.parent)
    cfg = argparse.Namespace(suite=suite, train_cap=0, query_cap=0, tabarena_repeats=10)
    split, _, y, _, target, tr, te = next(itertools.islice(scale._tables(cfg, task), j, None))
    classes, inv = np.unique(y, return_inverse=True)
    tag, parent = ("ratios", "access") if access else ("predict", "main")
    result = json.loads((BASE / tag / f"{i}.json").read_text())
    meta = result["meta"]
    if meta["row_key"] != scale._key(suite, name, split, tr, te) or not np.isin(target, classes).all():
        raise ValueError("Split or vocabulary mismatch")
    truth = torch.as_tensor(inv, device="cuda")
    payload = torch.load(BASE / parent / f"{i}.pt", weights_only=True, map_location="cpu")
    baseline = torch.load(BASE / "original" / f"{i}.pt", weights_only=True, map_location="cpu")
    original = json.loads((BASE / "original" / f"{i}.json").read_text())
    novel = baseline["novel"].numpy()
    if meta != payload["meta"] or int(novel.sum()) != original["novel"]:
        raise ValueError("Independent full data changed")
    rows = []
    for report, data in zip(result["rows"], payload["rows"], strict=True):
        trial = report["trial"]
        if data["trial"] != trial:
            raise ValueError("Wrong trial")
        ids, order = data["ids"].cuda(), data["order"].cuda()
        if (report["assigned"] != fingerprint(ids) or report["folds"] != fingerprint(order)
                or not torch.equal(ids, ids.unique(sorted=True)) or len(ids) != (len(y)+3)//4):
            raise ValueError("Stale ordered support or folds")
        path = BASE / "logits" / parent / f"{i}_{trial}.pt"
        saved = torch.load(path, weights_only=True, map_location="cuda")
        if report["raw_hash"] != fingerprint(saved["raw"]):
            raise ValueError("Changed direct truncation")
        states = {}
        extra = {}
        if access:
            _ablation(i, trial, truth, data, report, ids, order)
        else:
            if report["both"]["evidence"] != fingerprint(data["both"]["z"], data["both"]["m"]):
                raise ValueError("Stale shallow evidence")
            if (report["both"]["output"] != fingerprint(saved["direct"]) or
                    not torch.equal(saved["direct"].cpu(), data["both"]["z"][len(ids):])):
                raise ValueError("Different late output")
            if original["assignment"] != fingerprint(saved["full"]):
                raise ValueError("Unmatched full replay")
            if len(classes) <= 10:
                extra, states = projections(saved, report["both"]["gram"])
        # The scoring boundary is downstream of the exact stored predictions.
        prob = {k: z.softmax(1).cpu().numpy() for k, z in saved.items()}
        compare = {k: _metrics(p, target, classes) for k, p in prob.items()}
        for k, scores in compare.items():
            if any(abs(report["metrics"][k][key] - scores[key]) > 1.e-10 for key in KEYS):
                raise ValueError(("Archived probabilities did not replay", i, trial, k))
        if access:
            for level in ("p25", "p50", "p100"):
                a, b = level + "_late", level + "_proposed"
                states.update({level+"_"+t: v for t, v in _tally(prob[a], prob[b], target, classes).items()})
        else:
            states.update(_tally(prob["late"], prob["proposed"], target, classes))
            prob["full"] = baseline["prob"].numpy()
            compare["full"] = _metrics(prob["full"], target, classes)
            if any(abs(compare["full"][k] - original["product"][k]) > 1.e-10 for k in KEYS):
                raise ValueError("Wrong original reference")
            for key, z in extra.items():
                compare[key] = _metrics(z.softmax(1).cpu().numpy(), target, classes)
        for key, p in prob.items():
            compare["novel_" + key] = _metrics(p[novel], target[novel], classes)
        values = {f"{arm}_{k}": v for arm, scores in compare.items() for k, v in scores.items()}
        rows.append(dict(**meta, trial=trial, novel=int(novel.sum()), **states, **values))
    return rows


@torch.no_grad()
def main() -> None:
    """Only write new files. An interrupted run resumes by skipping completed reviews."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--access", action="store_true")
    parser.add_argument("--watch", type=int, default=0)
    args = parser.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(1)
    root = BASE / ("check_access" if args.access else "check_main")
    source = BASE / ("ratios" if args.access else "predict")
    root.mkdir(parents=True, exist_ok=True)
    jobs = manifest()
    pending = list(range(args.worker, len(jobs), args.count))
    stamp = time.time()
    while pending:
        todo = []
        for i in pending:
            path = root / f"{i}.json"
            if path.exists():
                continue
            if not (source / path.name).exists() or not (BASE / "original" / path.name).exists():
                todo.append(i)
                continue
            try:
                rows = audit(i, *jobs[i], args.access)
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(rows, allow_nan=False))
                os.link(tmp, path)
                tmp.unlink()
                print("ok", i, rows[0]["dataset"], flush=True)
            except Exception:
                traceback.print_exc()
                print("failed", i, flush=True)
            stamp = time.time()
        pending = todo
        if not pending or time.time() - stamp >= args.watch:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
