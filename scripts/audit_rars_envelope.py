"""Bound what pure output interpolation can do with the two sealed endpoints.

    CUDA_VISIBLE_DEVICES=4 python scripts/audit_rars_envelope.py 0 1
    CUDA_VISIBLE_DEVICES=4 python scripts/audit_rars_envelope.py 0 1 --recipe union

Post-scoring only, no predictive parameters or test-selected predictions are
returned. The double precision intervals represent all convex weights, with
ties included on both sides of possible threshold crossings. Only for native
tasks. Strict dominance diagnostics use the *original* saved FP32 scores.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from audit_rars_value_predictions import _metrics, projections
from compare_selective_paper import bench, scale
from study_rars_joint import ARENA, TALENT
from study_rars_value import BASE, fingerprint, manifest

OUT = BASE / "envelope_final"
BINS = 10_000
KNOTS = 256
TILE = 2**22
PAD = 2.e-10
SPACES = ("logit", "prob")
ARMS = ("prior", "direct", "late", "proposed")


# ---- Linear decision intervals
def _ratio(num: Tensor, den: Tensor) -> Tensor:
    return torch.where(den != 0, num / den, 0.)


def _decisions(y: Tensor, x: Tensor, z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    k = torch.arange(x.size(1), device=x.device)
    left, right = x.gather(1, y[:, None])-x, z.gather(1, y[:, None])-z
    slope = right - left
    crossing = _ratio(-left, slope)
    flat_miss = (slope == 0) & ((left < 0) | ((left == 0) & (k < y[:, None])))
    permanent_miss = flat_miss | ((slope != 0) & (left <= 0) & (right <= 0))
    enter = torch.where((left < 0) & (right > 0), crossing, -torch.inf).amax(1)
    leave = torch.where((left > 0) & (right < 0), crossing, torch.inf).amin(1)
    return ~permanent_miss.any(1), enter, leave


def _count(first: Tensor, stop: Tensor, ok: Tensor, bins: int) -> Tensor:
    """Count half-open integer intervals by two histograms and a prefix sum."""
    a, b = first.clamp(0, bins).long(), stop.clamp(0, bins).long()
    valid = ok & (b > a)
    diff = a.new_zeros(bins+1)
    diff.scatter_add_(0, a, valid.long())
    diff.scatter_add_(0, b, -valid.long())
    return diff.cumsum(0)[:-1]


def accuracy_curve(y: Tensor, x: Tensor, z: Tensor, bins: int = BINS) -> Tensor:
    """Lower and upper fraction correct, followed by both exact endpoints."""
    ok, a, b = _decisions(y, x, z)
    # Restrict to 0<t<1 first. The exterior endpoints are handled separately.
    ok = ok & (b+PAD >= a)
    lower = _count(((a+PAD)*bins).floor()+1, ((b-PAD)*bins).floor(), ok, bins)
    upper = _count(((a-PAD)*bins).floor(), ((b+PAD)*bins).floor()+1, ok, bins)
    ends = torch.stack([(s.argmax(1) == y).sum() for s in (x, z)])
    return torch.cat((torch.stack((lower, upper)), ends.expand(2, -1)), 1).double()/len(y)


def identity_changes(y: Tensor, prob: dict[str, Tensor], native: Tensor, direct: Tensor) -> dict:
    """Changes on strictly common choices, and on every other row."""
    m, n = native.topk(2, 1), direct.topk(2, 1)
    common = ((m.indices[:, 0] == n.indices[:, 0]) & (m.values[:, 0] > m.values[:, 1])
              & (n.values[:, 0] > n.values[:, 1]))
    a = prob["late"].argmax(1) == y
    b = prob["proposed"].argmax(1) == y
    count = torch.stack((common.sum(), (common & ~a & b).sum(), (common & a & ~b).sum(),
                         (~common & ~a & b).sum(), (~common & a & ~b).sum(),
                         (common & (m.indices[:, 0] != prob["late"].argmax(1))).sum()))
    return _as_metrics(count, len(y))


def _as_metrics(count: Tensor, total: int) -> dict:
    fields = ("common", "common_fixed", "common_broken", "other_fixed", "other_broken", "rounding")
    out = dict(zip(fields, (count.double()/total).tolist(), strict=True))
    out["n"] = total
    for group in ("common", "other"):
        out[group+"_delta"] = out[group+"_fixed"] - out[group+"_broken"]
    return out


# ---- Pairwise binary ranking with possible and guaranteed crossings
def _contribution(diff: Tensor) -> Tensor:
    return 1 + diff.sign().to(torch.int8)


def _events(diff: Tensor, i: Tensor, value: Tensor) -> None:
    diff.scatter_add_(0, i, value)


def _crossings(buf: Tensor, x: Tensor, z: Tensor, bins: int) -> None:
    """Accumulate each pair twice for a strict win, once for a constant tie."""
    # Columns 0..bins hold differences. Extra columns store exact endpoints.
    buf[:, -2] += _contribution(x).sum()
    buf[:, -1] += _contribution(z).sum()
    buf[:, 0] += _contribution(torch.where(x == 0, z, x)).sum()
    reverse = ((x < 0) & (z > 0)) | ((x > 0) & (z < 0))
    x0, z0 = x[reverse], z[reverse]
    w = x0 / (x0-z0)
    first = ((w-PAD)*bins).floor().long().clamp_(0, bins-1)
    stop = ((w+PAD)*bins).floor().long().clamp_(0, bins-1) + 1
    inc = z0 > x0
    update = 4*inc.long()-2
    _events(buf[0], torch.where(inc, stop, first), update)
    _events(buf[1], torch.where(inc, first, stop), update)


def rank_curves(
    y: Tensor,
    x: Tensor,
    z: Tensor,
    prob: dict[str, Tensor],
    bins: int = BINS,
    tile: int = TILE,
) -> tuple[dict, dict]:
    """Compute both AUC intervals and changes using bounded GPU memory."""
    buffers = {name: y.new_zeros((2, bins+3)) for name in SPACES}
    dx, dz = x[:, 1]-x[:, 0], z[:, 1]-z[:, 0]
    entries = [dx, dz, x.softmax(1)[:, 1], z.softmax(1)[:, 1], prob["late"][:, 1], prob["proposed"][:, 1]]
    # Use the scorer-normalized last two probabilities for all fixed-weight changes.
    stack = torch.stack(entries)
    positives, negatives = stack[:, y == 1], stack[:, y == 0]
    total = positives.size(1) * negatives.size(1)
    if total == 0:
        raise ValueError("AUC needs both classes")
    stat = y.new_zeros(6)
    size = max(1, tile//negatives.size(1))
    for pos in positives.split(size, 1):
        a, b, c, d, before, after = (pos[:, :, None]-negatives[:, None, :]).flatten(1)
        _crossings(buffers["logit"], a, b, bins)
        _crossings(buffers["prob"], c, d, bins)
        agree = ((a > 0) & (b > 0)) | ((a < 0) & (b < 0))
        delta = _contribution(after) - _contribution(before)
        good, bad = delta.clamp_min(0), -delta.clamp_max(0)
        stat += torch.stack((2*agree.sum(), (agree*good).sum(), (agree*bad).sum(),
                             (~agree*good).sum(), (~agree*bad).sum(),
                             2*(agree & (a.sign() != before.sign())).sum()))
    curves = {k: torch.cat((m[:, :bins].cumsum(1), m[:, -2:]), 1).double()/(2*total)
              for k, m in buffers.items()}
    return curves, _as_metrics(stat, 2*total) | {"n": total}


# ---- Proper scoring rule, certified by tangent lower bounds
def loss_curves(y: Tensor, x: Tensor, z: Tensor, knots: int = KNOTS) -> dict[str, Tensor]:
    """Per-bin loss and derivative at the midpoint for the two convex families."""
    t = (torch.arange(knots, device=y.device, dtype=x.dtype) + .5) / knots
    curve = {k: x.new_zeros(2, knots) for k in SPACES}
    for a, b, truth in zip(*(v.split(1024) for v in (x, z, y)), strict=True):
        a, b = a - a.gather(1, truth[:, None]), b - b.gather(1, truth[:, None])
        diff = b-a
        mix = a.unsqueeze(2) + t*diff.unsqueeze(2)
        val = mix.logsumexp(1)
        slope = ((mix-val[:, None]).exp() * diff[:, :, None]).sum(1)
        curve["logit"] += torch.stack((val.sum(0), slope.sum(0)))
        pa, pb = (-a.logsumexp(1, keepdim=True)).exp(), (-b.logsumexp(1, keepdim=True)).exp()
        q = (1.-t)*pa + t*pb
        curve["prob"] += torch.stack((-q.log().sum(0), ((pa-pb)/q).sum(0)))
    return {name: pair / len(y) for name, pair in curve.items()}


def interval(curve: np.ndarray, metric: str) -> tuple[float, float]:
    """Enclose the optimal score in natural units using the averaged curves."""
    if metric == "logloss":
        value, derivative = curve
        return float((value - np.abs(derivative)/(2*len(value))).min()), float(value.min())
    return float(curve[0].max()), float(curve[1].max())


# ---- Check archived scores and reduce events; no data-dependent predictions are emitted
def _flatten(data: dict, prefix: str) -> dict:
    return {prefix + "_" + k: v for k, v in data.items()}


def measure(saved: dict, y: Tensor, suite: str) -> tuple[dict, dict, dict]:
    """Curve data, point comparisons and response matrix for the loss diagnostic."""
    # Mirror eval_clf.metrics after FP32 softmax. Row sums vary slightly in
    # floating point, so omitting its FP64 renormalization can change ranks.
    prob = {}
    for k in ARMS:
        a = np.clip(saved[k].softmax(1).cpu().numpy().astype(np.float64), 1.e-15, None)
        a /= a.sum(1, keepdims=True)
        prob[k] = torch.as_tensor(a, device=y.device)
    x, z = (saved[k].double() for k in ARMS[:2])
    result = {f"{k}_acc": float((v.argmax(1) == y).double().mean()) for k, v in prob.items()}
    curves, extra = {}, {}
    for space in SPACES:
        a, b = (x, z) if space == "logit" else (x.softmax(1), z.softmax(1))
        curves["acc_"+space] = accuracy_curve(y, a, b)
    result.update(_flatten(identity_changes(y, prob, x, z), "acc"))
    if suite == "tabarena":
        if x.size(1) == 2:
            rank, stats = rank_curves(y, x, z, prob)
            curves.update(_flatten(rank, "auc"))
            result.update(_flatten(stats, "auc"))
        else:
            curves.update(_flatten(loss_curves(y, x, z), "logloss"))
            for name in ARMS:
                s = saved[name].double()
                result[name+"_logloss64"] = float((s.logsumexp(1)-s.gather(1, y[:, None]).flatten()).mean())
            # For an aggregate convex score bound, retain two centered component arrays
            # on the server only. Never load them as features or as a prediction source.
            v = torch.stack([a-a.gather(1, y[:, None]) for a in (x, z)], 2)
            extra["loss"] = v.cpu().numpy()
    return {k: t.cpu().numpy() for k, t in curves.items()}, result, extra


def score(i: int, task: dict, j: int, folder: Path, recipe: str = "main") -> dict:
    """Compute bounds from archived native order and independent benchmark labels."""
    origin = BASE / ("union" if recipe == "union" else "predict")
    logits = origin / "logits" if recipe == "union" else BASE / "logits" / "main"
    release = json.loads((origin / f"{i}.json").read_text())
    meta = release["meta"]
    if meta["idx"] != i or meta["dataset"] != task["dataset"] or meta["suite"] != task["suite"]:
        raise ValueError("Catalog mismatch")
    if meta["c"] > 10:
        return dict(meta=meta, skip="coded")
    suite = meta["suite"]
    bench.BENCH = ARENA if suite == "tabarena" else str(TALENT.parent.parent)
    cfg = argparse.Namespace(suite=suite, train_cap=0, query_cap=0, tabarena_repeats=10)
    split, _, train, _, truth, tr, te = next(itertools.islice(scale._tables(cfg, task), j, None))
    classes = np.unique(train)
    if meta["row_key"] != scale._key(suite, meta["dataset"], split, tr, te) or not np.isin(truth, classes).all():
        raise ValueError("Wrong split")
    y = torch.as_tensor(np.searchsorted(classes, truth), device="cuda")
    rows, values = [], {}
    if [r["trial"] for r in release["rows"]] != [17, 71, 209]:
        raise ValueError("Wrong trials")
    for row in release["rows"]:
        trial = row["trial"]
        archive = logits / f"{i}_{trial}.pt"
        saved = torch.load(archive, weights_only=True, map_location="cuda")
        if recipe == "union":
            if any(fingerprint(saved[k]) != row["hashes"][k] for k in ("raw", "write", *ARMS)):
                raise ValueError(("Archived endpoint changed", i, trial))
            if row["direct_weight"] != .60 or row["output"] != row["hashes"]["direct"]:
                raise ValueError("Different donor or fusion weight")
        else:
            if fingerprint(saved["direct"]) != row["both"]["output"] or fingerprint(saved["raw"]) != row["raw_hash"]:
                raise ValueError("Different evidence")
            projections(saved, row["both"]["gram"])
        # A small numerical check on the exact affine combination; including prior.
        for a, b in (("prior", "late"), ("write", "proposed")):
            if not torch.equal(saved[a].lerp(saved["direct"], .60), saved[b]):
                raise ValueError("Fusion not matched")
        curves, measured, special = measure(saved, y, suite)
        for name in ARMS:
            v = _metrics(saved[name].softmax(1).cpu().numpy(), truth, classes)
            for key, value in v.items():
                if not np.isfinite(value) or abs(value-row["metrics"][name][key]) > 1.e-10:
                    raise ValueError(("Original metric mismatch", i, trial, name, key))
            measured.update(_flatten(v, name))
        for key in ("acc", "auc"):
            if key+"_n" in measured:
                gap = measured["proposed_"+key] - measured["late_"+key]
                projected = measured[key+"_common_delta"] + measured[key+"_other_delta"]
                if abs(projected-gap) > 5.e-10:
                    raise ValueError(("Event decomposition mismatch", i, trial, key, projected, gap))
        for key, curve in curves.items():
            metric = key.split("_")[0]
            lo, hi = interval(curve, metric)
            if not np.isfinite(curve).all() or lo > hi+1.e-12:
                raise ValueError("Invalid interval")
            if metric != "logloss" and (np.any(curve[0] > curve[1]) or curve.min() < 0 or curve.max() > 1):
                raise ValueError("Invalid rank or accuracy curve")
            values[f"{key}_{trial}"] = curve
            measured[key+"_lo"], measured[key+"_hi"] = lo, hi
        if special:
            values[f"loss_{trial}"] = special["loss"]
        rows.append(dict(trial=trial, assigned=row["assigned"], **measured))
    with (folder / "values" / f"{i}.npz").open("xb") as f:
        np.savez_compressed(f, **values)
    return dict(meta=meta, rows=rows)


@torch.no_grad()
def main() -> None:
    """Write a separate archive on the evaluation server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("--indices", nargs="+", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--recipe", choices=("main", "union"), default="main")
    parser.add_argument("--available", action="store_true", help="Audit complete trials while scoring is in progress")
    args = parser.parse_args()
    origin = BASE / ("union" if args.recipe == "union" else "predict")
    if not args.out:
        args.out = BASE / "union_bounds" if args.recipe == "union" else OUT
    if not 0 <= args.worker < args.count:
        parser.error("Worker index outside assigned partitions")
    warnings.filterwarnings("once")
    torch.set_num_threads(1)
    (args.out / "values").mkdir(parents=True, exist_ok=True)
    jobs = manifest()
    for i in (args.indices or range(len(jobs)))[args.worker::args.count]:
        path = args.out / f"{i}.json"
        if path.exists():
            continue
        if args.available and not (origin / path.name).is_file():
            continue
        start = time.monotonic()
        result = score(i, *jobs[i], args.out, args.recipe)
        tmp = path.with_suffix(f".{os.getpid()}.partial")
        tmp.write_text(json.dumps(result, allow_nan=False))
        os.link(tmp, path)
        tmp.unlink()
        print("verified", i, result["meta"]["dataset"], round(time.monotonic()-start, 3), flush=True)


if __name__ == "__main__":
    main()
