"""Joint residual-evidence evaluation, classification. Run only after locking the recipe.

    bash scripts/run_rars_union.sh uclass01 4 4 2
    python scripts/report_rars_union.py --out results/value/union/report

All arms use one shared native support and a single readout for the main
factorial experiment. Compare the data, original forest calibration, native
logits and late control bitwise with the independently ordered strong baseline.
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
from unittest.mock import patch
import warnings

import torch
from torch import Tensor

import _rars_compact_score as core
import _rars_rei_recipe as recipe
from _rars_frame_write import write_frame
from _rars_value_fit import Readout, pooled
from _rars_value_fixed import fixed_codes
from _rars_value_predict import collapse
from _rars_value_selection import select
from _rars_value_write import Head, decode, encoded, open_heads, prior
from audit_rars_coded import _metrics
from audit_rars_stable import ATTRIBUTES, ROOT as STABLE
from compare_selective_paper import SEEDS, _bounded, bench
from study_rars_compact import FOLDER, _costs, read_forest
from study_rars_frame_full import _jobs
from study_rars_value import BASE, fingerprint, load_split, manifest, phase, receiver_order, restricted

ROOT = BASE / "union"
WEIGHTS = (50, 55, 65, 70, 75, 80)
CORE = ("raw", "prior", "direct", "write", "late", "proposed")
GRID = tuple(k + str(w) for k in ("late", "proposed") for w in WEIGHTS)
ABLATIONS = (*recipe.COMPONENTS, "dictionary", "frame_same")
ARMS = CORE + GRID + ABLATIONS + tuple(t + "_write" for t in ABLATIONS)


# ---- Read the same observations and validate an independent historical estimate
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
    pattern, tree = core.VARIANTS["forest"]
    with restricted(len(y)*c >= 1_000_000), phase(stages, "forest"):
        design = [core._groups(block, pattern, tree) for block in obs]
        score = recipe.calibrate(y[ids], u, order, design)
    with restricted(len(y)*c >= 1_000_000):
        archive = pooled(y[ids], u, order, *design)
        old = decode(heads, [h.raw + prior(h.mapping[y], h.mapping[y[ids]], h.table.c) for h in heads],
                     archive.logits[len(ids):], recipe.CLASS_WEIGHT)
    record = dict(trial=trial, seed=seed, assigned=fingerprint(ids), folds=fingerprint(order), k=len(ids),
                  raw_hash=fingerprint(raw), code=fingerprint(*(h.mapping for h in heads)),
                  neural=sum(sum(h.ctx.cost.values()) for h in heads), selection=int(choice.matrix),
                  stages=stages, trees=bills, old_field=fingerprint(archive.logits, archive.parts),
                  old_late=fingerprint(old))
    return record, heads, y[ids], order, score


def _predict(
    heads: list[Head], y: Tensor, target: Tensor, order: Tensor, score: Readout,
) -> tuple[dict, dict]:
    """Take no outcomes. Every proposed/control pair shares its exact direct tensor."""
    k, c = len(target), score.logits.size(1)
    direct = score.logits[k:]
    prob = (score.logits - prior(y, target, c)).softmax(1)
    field = recipe.categorical(y, target, score, order)
    digest = fingerprint(score.logits, score.parts)
    values, stages, maps, trace = {}, {}, {}, []
    for j, head in enumerate(heads):
        h = head.ctx.hidden[0]
        offset = prior(head.mapping[y], head.mapping[target], head.table.c)
        values.setdefault("late", []).append(head.raw + offset)
        before = fingerprint(h, head.mapping, offset, head.raw, field.scores, order)
        for name in ("proposed", *ABLATIONS):
            tag = f"head{j}"
            with phase(stages.setdefault(name, {}), tag):
                if name == "dictionary":
                    a, b = core.components(head, target, prob, score.parts, order)
                    change = .25 * (a+b)
                elif name == "frame_same":
                    change = write_frame(head, target, prob, score.parts, order)
                else:
                    change = recipe.update(h, field, name)
            if not torch.isfinite(change).all():
                raise ValueError(("Nonfinite intervention", name))
            value = head.ctx.evaluate(change[None])
            if value.key != head.ctx.key or value.k != k or head.ctx.cost != value.cost:
                raise ValueError(("Native support or cost changed", name))
            values.setdefault(name, []).append(value.logits + offset)
            if name == "proposed":
                maps[tag] = fingerprint(change)
                trace.append(dict(view=before, train=float(change[:k].norm() / h[:k].float().norm().clamp_min(1.e-8)),
                                  query=float(change[k:].norm() / h[k:].float().norm().clamp_min(1.e-8))))
        if before != fingerprint(h, head.mapping, offset, head.raw, field.scores, order):
            raise ValueError("Mutated shared view")
    result = {"raw": collapse(heads), "direct": direct}
    for name, fields in values.items():
        single = {"proposed": "write", "late": "prior"}.get(name, name+"_write")
        result[single] = collapse(heads, fields)
        result[name] = decode(heads, fields, direct, recipe.CLASS_WEIGHT)
        if name in ("proposed", "late"):
            for w in WEIGHTS:
                result[name+str(w)] = decode(heads, fields, direct, w*.01)
    if set(result) != set(ARMS) or not all(torch.isfinite(t).all() for t in result.values()):
        raise ValueError("Incomplete or nonfinite output")
    if digest != fingerprint(score.logits, score.parts):
        raise ValueError("Shallow score mutated")
    cert = dict(field=digest, output=fingerprint(direct), groups=score.parts.size(2),
                direct_weight=recipe.CLASS_WEIGHT, writes=stages, message=maps, trace=trace,
                hashes={k: fingerprint(v) for k, v in result.items()})
    return result, cert


def _check(info: dict, cert: dict, ref: dict, ordered: dict) -> None:
    if any(info[k] != ref[k] or info[k] != ordered[k] for k in ATTRIBUTES):
        raise ValueError("Changed row, selection, code, tree, neural cost or raw score")
    for name, stage in info["stages"].items():
        if stage.get("matmul", 0) != ref["stages"][name].get("matmul", 0):
            raise ValueError(("Changed measurement cost", name))
    if (info["old_field"] != ordered["certificates"]["forest"]["field"]
            or info["old_late"] != ordered["hashes"]["forest_late"]):
        raise ValueError("Original forest endpoint mismatch")
    if cert["hashes"]["raw"] != ordered["hashes"]["raw"]:
        raise ValueError("Upstream mismatch")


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
            rows.append(dict(**{k: info[k] for k in ATTRIBUTES if k != "trees"}, **cert, old_field=info["old_field"],
                             old_late=info["old_late"], calibration=info["stages"]["forest"], metrics=scores))
            del output, heads, score, stored
    return dict(meta=meta, rows=rows)


@torch.no_grad()
def main() -> None:
    """Run isolated workers. Every unverified split must be explicitly replayed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("worker", type=int)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--indices", type=int, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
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
