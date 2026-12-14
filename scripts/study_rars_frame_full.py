"""Supplementary 1,340-split replay for class-centered additive coordinates.

    bash scripts/run_rars_frame.sh framefull 0 8
    python scripts/report_rars_frame.py --out results/value/frame/report

Use only archived shallow training measurements. Recompute ordered real
rows, raw context, likelihood and the original intervention before scoring.
The reference is the deterministic single-calibration archive. No scores
are used to make predictions. Logits stay on the evaluation server.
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
from typing import Iterator
from unittest.mock import patch
import warnings

import torch
from torch import Tensor

import _rars_compact_score as core
from _rars_frame_write import CONTROLS, write_frame
from _rars_value_fit import Readout, pooled
from _rars_value_fixed import fixed_codes
from _rars_value_predict import collapse
from _rars_value_selection import select
from _rars_value_write import Head, decode, encoded, open_heads, prior
from audit_rars_coded import _metrics
from audit_rars_stable import ATTRIBUTES, ROOT as STABLE
from compare_selective_paper import SEEDS, _bounded, bench
from study_rars_compact import FOLDER, _costs, read_forest
from study_rars_value import BASE, fingerprint, load_split, manifest, phase, receiver_order, restricted

ROOT = BASE / "frame"
WEIGHTS = (50, 55, 65, 70, 75, 80)
CORE = ("raw", "prior", "direct", "write", "late", "proposed")
GRID = tuple(k + str(w) for k in ("late", "proposed") for w in WEIGHTS)
BENCHMARK = ("dictionary", "dictionary_write")
ARMS = CORE + GRID + BENCHMARK + CONTROLS + tuple(t+"_write" for t in CONTROLS)


# ---- The same immutable shallow measurements for every branch
def _read(
    draw: int, trial: int, meta: dict, views: list, y: Tensor, bank: dict,
) -> tuple[dict, list[Head], Tensor, Tensor, Readout]:
    seed = bench._seed(meta["dataset"], meta["split"], trial)
    x, q, c = views[0][0].x.float(), views[0][0].query.float(), meta["c"]
    choice = select(x, y, seed)
    ids = choice.ids
    order, stages = receiver_order(ids, seed), {}
    u, obs, bills = core._fields(x, y, q, ids, seed, c, bank, draw, meta, stages)
    heads = open_heads(views, ids)
    raw = collapse(heads)
    pattern, tree = core.VARIANTS["compact"]
    with restricted(len(y)*c >= 1_000_000), phase(stages, "compact"):
        design = [core._groups(block, pattern, tree) for block in obs]
        score = pooled(y[ids], u, order, *design)
    record = dict(trial=trial, seed=seed, assigned=fingerprint(ids), folds=fingerprint(order), k=len(ids),
                  raw_hash=fingerprint(raw), code=fingerprint(*(h.mapping for h in heads)),
                  neural=sum(sum(h.ctx.cost.values()) for h in heads), selection=int(choice.matrix),
                  stages=stages, trees=bills)
    return record, heads, y[ids], order, score


def _predict(
    heads: list[Head], y: Tensor, target: Tensor, order: Tensor, score: Readout,
) -> tuple[dict, dict]:
    k, c = len(target), score.logits.size(1)
    direct = score.logits[k:]
    prob = (score.logits - prior(y, target, c)).softmax(1)
    values, stages, maps = {}, {}, {}
    for j, head in enumerate(heads):
        offset = prior(head.mapping[y], head.mapping[target], head.table.c)
        values.setdefault("late", []).append(head.raw + offset)
        for name in ("dictionary", "frame", *CONTROLS):
            if name == "dictionary":
                a, b = core.components(head, target, prob, score.parts, order)
                change = .25*(a+b)
            else:
                step = stages.setdefault(name, {})
                with phase(step, f"head{j}"):
                    change = write_frame(head, target, prob, score.parts, order, name)
                expected = 2*change.size(0)*change.size(1)*c*(1 if name == "logarithm" else 5)
                if step[f"head{j}"]["matmul"] != expected:
                    raise ValueError(("Unexpected projection cost", name, expected, step))
            value = head.ctx.evaluate(change[None])
            if value.key != head.ctx.key or value.k != k or head.ctx.cost != value.cost:
                raise ValueError("Changed native trace")
            values.setdefault(name, []).append(value.logits + offset)
            if name == "frame":
                maps[f"head{j}"] = fingerprint(change)
    result = {"raw": collapse(heads), "direct": direct}
    for name, fields in values.items():
        single = {"frame": "write", "late": "prior"}.get(name, name+"_write")
        result[single] = collapse(heads, fields)
        label = "proposed" if name == "frame" else name
        result[label] = decode(heads, fields, direct, .60)
        if label in ("proposed", "late"):
            for w in WEIGHTS:
                result[label+str(w)] = decode(heads, fields, direct, w*.01)
    if set(result) != set(ARMS) or not all(torch.isfinite(t).all() for t in result.values()):
        raise ValueError("Incomplete or nonfinite output")
    cert = dict(field=fingerprint(score.logits, score.parts), output=fingerprint(direct), groups=score.parts.size(2),
                direct_weight=.60, writes=stages, message=maps, hashes={k: fingerprint(v) for k, v in result.items()})
    return result, cert


# ---- Match the independent original and ordered archives before scoring
def _check(info: dict, cert: dict, ref: dict, ordered: dict) -> None:
    if any(info[k] != ref[k] or info[k] != ordered[k] for k in ATTRIBUTES):
        raise ValueError("Changed row, selection, code, tree, neural cost or raw score")
    for name, stage in info["stages"].items():
        if stage.get("matmul", 0) != ref["stages"][name].get("matmul", 0):
            raise ValueError(("Changed measurement cost", name))
    known = ordered["certificates"]["compact"]
    for k in ("field", "output", "groups", "direct_weight"):
        if cert[k] != known[k]:
            raise ValueError(("Not the same evidence", k))
    compare = (("raw", "raw"), ("late", "compact_late"), ("dictionary", "compact_proposed"))
    for name, parent in compare:
        if cert["hashes"][name] != ordered["hashes"][parent]:
            raise ValueError(("Fixed upstream failed to reproduce bitwise", name))


def evaluate(idx: int, task: dict, j: int, wide: bool, root: Path) -> dict:
    """One split, three separately charged draws, never transfer test targets to the reader."""
    meta, old, y, classes, truth = load_split(idx, task, j)
    first = json.loads((FOLDER / "scores" / f"{idx}.json").read_text())
    ordered = json.loads((STABLE / f"{idx}.json").read_text())
    if first["meta"] != meta or ordered["meta"] != meta:
        raise ValueError("Split metadata mismatch")
    views = encoded(old, y, len(classes))
    bank = read_forest(meta, wide)
    rows = []
    with fixed_codes(core) if meta["c"] > 10 else nullcontext():
        for pos, trial in enumerate(SEEDS):
            info, heads, target, order, score = _read(pos, trial, meta, views, y, bank)
            output, cert = _predict(heads, y, target, order, score)
            _check(info, cert, first["rows"][pos], ordered["rows"][pos])
            dest = root / "logits" / f"{idx}_{trial}.pt"
            if not dest.exists():
                temp = dest.with_suffix(f".{os.getpid()}.partial")
                torch.save({k: output[k].cpu() for k in CORE}, temp)
                os.link(temp, dest)
                temp.unlink()
            stored = torch.load(dest, weights_only=True, map_location="cpu")
            if set(stored) != set(CORE) or any(fingerprint(v) != cert["hashes"][name] for name, v in stored.items()):
                raise ValueError("Saved prediction not reproduced")
            scores = _metrics(output, truth, classes)
            rows.append(dict(**{k: info[k] for k in ATTRIBUTES if k != "trees"}, **cert, metrics=scores))
            del output, heads, score, stored
    return dict(meta=meta, rows=rows)


def _jobs(args: argparse.Namespace, costs: dict) -> Iterator[tuple[int, Path]]:
    root = args.out
    tickets = root / ("tickets" if args.indices is None else "retry_"+args.run)
    tickets.mkdir(parents=True, exist_ok=True)
    (root/"logits").mkdir(exist_ok=True)
    for i in sorted(args.indices or costs, key=lambda k: -costs[k][0]):
        final = root / f"{i}.json"
        if final.exists():
            continue
        try:
            with (tickets / str(i)).open("x") as f:
                f.write(f"{args.run} {args.worker}\n")
        except FileExistsError:
            continue
        yield i, final


@torch.no_grad()
def main() -> None:
    """Run isolated workers. Every unverified split must be explicitly replayed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("worker", type=int)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--indices", type=int, nargs="+")
    args = parser.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    jobs, errors = manifest(), 0
    shape = _costs(len(jobs))
    with _bounded(), patch.object(core, "metric", partial(core.metric, ordered=True)):
        for idx, file in _jobs(args, shape):
            start = time.monotonic()
            print("begin", idx, jobs[idx][0]["dataset"], flush=True)
            try:
                value = evaluate(idx, *jobs[idx], wide=shape[idx][1], root=args.out)
                tmp = file.with_suffix(f".{os.getpid()}.partial")
                tmp.write_text(json.dumps(value, allow_nan=False))
                os.link(tmp, file)
                tmp.unlink()
                print("done", idx, round(time.monotonic()-start, 3), flush=True)
            except Exception:
                errors += 1
                traceback.print_exc()
            torch.cuda.empty_cache()
    if errors:
        raise ValueError(("Unverified comparisons", errors))


if __name__ == "__main__":
    main()
