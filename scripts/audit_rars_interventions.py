"""Check counterpart, norm and reading range with strong late fusion. Run only on A800.

    bash scripts/run_rars_interventions.sh mechanism00 0 8 8 components --watch 6000
    bash scripts/run_rars_interventions.sh crossing00 0 8 8 cross --watch 6000

See docs/rars_value_interventions.md. No new candidate is selected here.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import warnings
from pathlib import Path
from typing import Iterator

import torch
from torch import Tensor

from _rars_value_access import scopes
from _rars_value_predict import _validate, collapse
from _rars_value_write import Head, components, decode, encoded, open_heads, prior
from compare_selective_paper import _bounded, bench
from study_rars_value import BASE, fingerprint, load_split, manifest, restricted

ROOT = BASE / "interventions"
LEVELS = ("p25", "p50", "p100")


# ---- Fixed readout, match amplitude and destroy different correspondences
def _equal(source: Tensor, reference: Tensor, order: Tensor) -> Tensor:
    def ratio(a: Tensor, b: Tensor) -> Tensor:
        norm = a.norm()
        return torch.where(norm > 0, b.norm() / norm.clamp_min(1.e-24), 0.)

    out = torch.empty_like(source)
    for fold in order.tensor_split(2):
        out[fold] = source[fold] * ratio(source[fold], reference[fold])
    k = len(order)
    out[k:] = source[k:] * ratio(source[:k], reference[:k])
    return out


def _row(source: Tensor, reference: Tensor) -> Tensor:
    num = reference.norm(dim=1, keepdim=True)
    den = source.norm(dim=1, keepdim=True)
    return source * (num / den.clamp_min(1.e-24))


def variants(
    mean: Tensor, contrast: Tensor, target: Tensor, order: Tensor, seed: int, stats: dict,
) -> Iterator[tuple[str, Tensor]]:
    """Control each message direction, scale and correspondence separately."""
    k = len(order)
    full = mean + contrast
    yield "proposed", full
    yield "common", mean
    yield "factor", contrast
    a, q = full.clone(), full.clone()
    a[k:] = 0.
    q[:k] = 0.
    yield "support", a
    yield "query", q
    del a, q
    for name, field in (("common", mean), ("factor", contrast)):
        adjusted = _equal(field, full, order)
        norms = []
        for fold in order.tensor_split(2):
            ref = full[fold].norm()
            if ref > 0:
                norms.append(float(adjusted[fold].norm() / ref))
        stats[name + "_scales"] = norms
        yield "norm_" + name, adjusted
    stats["empty_row"] = int(((mean.norm(dim=1) == 0) & (full.norm(dim=1) > 0)).sum())
    yield "row_common", _row(mean, full)
    rng = torch.Generator(device=order.device).manual_seed(seed + 557)
    yield "noise", _row(torch.randn(full.shape, generator=rng, device=full.device), full)
    perm = torch.arange(len(full), device=order.device)
    swap = perm.clone()
    for fold in order.tensor_split(2):
        perm[fold] = fold[torch.randperm(len(fold), device=order.device, generator=rng)]
        for label in target[fold].unique():
            ids = fold[target[fold] == label]
            swap[ids] = ids[torch.randperm(len(ids), device=order.device, generator=rng)]
    if not torch.equal(target[swap[:k]], target):
        raise RuntimeError("The label-preserving intervention crossed classes")
    stats["swapped"] = int((swap[:k] != torch.arange(k, device=swap.device)).sum())
    yield "swap_factor", mean + contrast[perm]
    yield "swap_label", full[swap]


def _eval(h: Head, message: Tensor) -> Tensor:
    result = h.ctx.evaluate(.25 * message[None])
    if result.key != h.ctx.key or result.cost != h.ctx.cost or result.k != h.ctx.k:
        raise ValueError("Different native context")
    return result.logits


def _field(
    state: dict, record: dict, visible: Tensor, target: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    z, m = state["z"].cuda(), state["m"].cuda()
    out = state["out"].cuda() if "out" in state else z[len(target):]
    p = (z - prior(visible, target, z.size(1))).softmax(1)
    if (fingerprint(z, m) != record["evidence"] or fingerprint(out) != record["output"]
            or record["weight"] != .60):
        raise ValueError("Changed score, observations or late weight")
    return p, m, out


def probe(
    heads: list[Head], data: dict, record: dict, labels: Tensor, ids: Tensor, order: Tensor,
) -> tuple[dict, dict]:
    """Only the two recipient interventions change. The final score is identical across paths."""
    target, ref = labels[ids], record["both"]
    p, m, out = _field(data["both"], ref, labels, target)
    logits, facts, offsets = {}, {}, []
    for i, h in enumerate(heads):
        shift = prior(h.mapping[labels], h.mapping[target], h.table.c)
        offsets.append(shift)
        logits.setdefault("late", []).append(h.raw + shift)
        terms = components(h, target, p, m, order)
        stats = facts[f"head{i}"] = {}
        for key, change in variants(*terms, target, order, data["seed"], stats):
            logits.setdefault(key, []).append(_eval(h, change) + shift)
    if fingerprint(*offsets) != ref["prior"]:
        raise ValueError("Changed prior")
    return {k: decode(heads, v, out, .60) for k, v in logits.items()}, facts


# ---- Cross all reading scopes while retaining the three original diagonal controls
def cross(
    heads: list[Head], data: dict, record: dict, labels: Tensor, ids: Tensor, order: Tensor,
) -> tuple[dict, dict]:
    """The outer prior and last refit follow O. The messages retain their own W prevalence."""
    target = labels[ids]
    writes = {"off": [h.raw for h in heads]}
    late = {}
    for tag, index in scopes(ids, len(labels), data["seed"]).items():
        ref = record["scopes"][tag]
        if ref["scope"] != fingerprint(index) or ref["limit"] != len(index):
            raise ValueError("Changed nested scope")
        visible = labels[index]
        p, m, out = _field(data[tag], ref, visible, target)
        written, adjustments = [], []
        for h in heads:
            adjustments.append(prior(h.mapping[visible], h.mapping[target], h.table.c))
            mean, contrast = components(h, target, p, m, order)
            written.append(_eval(h, mean + contrast))
        if fingerprint(*adjustments) != ref["prior"]:
            raise ValueError("Changed prevalence")
        writes[tag], late[tag] = written, (adjustments, out)
    scores = {}
    for o, (adjustments, out) in late.items():
        for w, logits in writes.items():
            adjusted = [v + shift for v, shift in zip(logits, adjustments)]
            scores[w + "_" + o] = decode(heads, adjusted, out, .60)
    return scores, {}


# ---- Replay identity and isolate the outcome-dependent step
def _replay(
    meta: dict, views: list, labels: Tensor, data: dict, orig: dict, mode: str,
) -> tuple[dict, dict, dict]:
    ids, order = _validate(data, labels, meta)
    heads = open_heads(views, ids)
    raw = collapse(heads)
    what = dict(raw_hash=fingerprint(raw), code=fingerprint(*(h.mapping for h in heads)),
                assigned=fingerprint(ids), folds=fingerprint(order), k=len(ids),
                seed=data["seed"], trial=data["trial"], original_ids=heads[0].ctx.key)
    if any(orig[k] != v for k, v in what.items()):
        raise RuntimeError("Changed row, seed, code, folds or raw predictions")
    if mode == "components":
        scores, facts = probe(heads, data, orig, labels, ids, order)
        alias = {k: k for k in ("late", "proposed", "common", "factor")}
        parent = "main"
    else:
        scores, facts = cross(heads, data, orig, labels, ids, order)
        alias = {w + "_" + o: o + "_" + key for o in LEVELS for w, key in (("off", "late"), (o, "proposed"))}
        parent = "access"
    path = BASE / "logits" / parent / f"{meta['idx']}_{data['trial']}.pt"
    archived = torch.load(path, weights_only=True, map_location="cpu")
    for name, expected in alias.items():
        if expected in archived and not torch.equal(scores[name].cpu(), archived[expected]):
            raise RuntimeError(("Archived logits differ", name))
    return scores, dict(**what, checks=facts), alias


def _run(idx: int, task: dict, j: int, mode: str) -> dict:
    parent, saved = ("main", "predict") if mode == "components" else ("access", "ratios")
    meta, old, labels, classes, truth = load_split(idx, task, j)
    views = encoded(old, labels, meta["c"])
    evidence = torch.load(BASE / parent / f"{idx}.pt", weights_only=True, map_location="cpu")
    report = json.loads((BASE / saved / f"{idx}.json").read_text())
    if meta != report["meta"] or meta != evidence["meta"]:
        raise ValueError("Incorrect split or input digest")
    rows = []
    for data, orig in zip(evidence["rows"], report["rows"], strict=True):
        with restricted(meta["n"] * meta["c"] >= 1_000_000):
            scores, record, check = _replay(meta, views, labels, data, orig, mode)
        metrics = {name: bench.metrics(truth, classes, x.softmax(1).cpu().numpy(), classes)
                   for name, x in scores.items()}
        for key, pair in check.items():
            if metrics[key] != orig["metrics"][pair]:
                raise RuntimeError(("Unequal score", key, pair))
        metrics = {tag: {k: float(v) for k, v in row.items()} for tag, row in metrics.items()}
        rows.append(dict(**record, metrics=metrics))
    return dict(meta=meta, rows=rows)


# ---- Atomic tickets, only after the official prediction was archived
def tickets(args: argparse.Namespace) -> Iterator[tuple[int, Path]]:
    root = ROOT / args.mode
    original = BASE / ("predict" if args.mode == "components" else "ratios")
    queue = args.indices or list(range(1340))
    if args.native_only:
        # All twelve two-digit cases are covered by the independent fixed-order audit.
        queue = [i for i in queue if json.loads((BASE / "original" / f"{i}.json").read_text())["c"] <= 10]
    folder = root / ("tickets" if args.indices is None else "retry_" + args.run)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.time()
    while queue:
        missing = []
        for idx in queue:
            dest = root / f"{idx}.json"
            key = folder / str(idx)
            if key.exists() or dest.exists():
                continue
            if not (original / f"{idx}.json").is_file():
                missing.append(idx)
                continue
            try:
                with key.open("x") as fp:
                    fp.write(f"{args.run} {args.worker}\n")
            except FileExistsError:
                continue
            yield idx, dest
            stamp = time.time()
        queue = missing
        if not queue or time.time() - stamp >= args.watch:
            break
        time.sleep(10)


@torch.no_grad()
def main() -> None:
    """Recompute the fixed diagnostics from immutable evidence on A800."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("worker", type=int)
    parser.add_argument("mode", choices=("components", "cross"))
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--native-only", action="store_true", help="Double-digit tasks use audit_rars_coded.py")
    parser.add_argument("--watch", type=int, default=0)
    args = parser.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    jobs = manifest()
    run = ROOT / "runs" / args.run
    with _bounded(), (run / f"part_{args.worker}.jsonl").open("x") as log:
        for idx, dest in tickets(args):
            start = time.time()
            print("begin", idx, jobs[idx][0]["dataset"], start, flush=True)
            tmp = run / f".{idx}.{args.worker}.partial"
            try:
                result = _run(idx, *jobs[idx], args.mode)
                tmp.write_text(json.dumps(result, allow_nan=False))
                os.link(tmp, dest)
                tmp.unlink()
                message = dict(idx=idx, dataset=result["meta"]["dataset"])
            except Exception as exc:
                traceback.print_exc()
                message = dict(idx=idx, error=str(exc))
            torch.cuda.empty_cache()
            message["seconds"] = time.time() - start
            print("done", message, flush=True)
            log.write(json.dumps(message) + "\n")
            log.flush()


if __name__ == "__main__":
    main()
