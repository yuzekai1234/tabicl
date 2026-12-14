"""Write dose by output dose at fixed support, view, native code and fusion.

    bash scripts/run_rars_unified.sh udose1 4 4 1 study_rars_union_access.py --watch 7200

Use only finished nested banks. Keep the native logits separate from the
readout-side prior in the 3 by 3 factorial. Evaluate outcomes only at the end.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
import time
import traceback
import warnings

import torch
from torch import Tensor

import _rars_rei_recipe as recipe
from _rars_reg_run import _claim
from _rars_value_access import scopes
from _rars_value_fit import Readout
from _rars_value_fixed import fixed_codes
from _rars_value_ledger import AUX, SCOPES
from _rars_value_predict import collapse
from _rars_value_selection import select
from _rars_value_write import Head, decode, encoded, open_heads, prior
from audit_rars_coded import _metrics
from compare_selective_paper import SEEDS, _bounded, bench
from study_rars_compact import _costs
from study_rars_union import ROOT as PRIMARY
from study_rars_union_banks import FOLDER, bank_file
from study_rars_value import fingerprint, load_split, manifest, phase, receiver_order, restricted

CROSS = tuple(f"w{w[1:]}_o{o[1:]}" for w in SCOPES for o in SCOPES if w != o)
ARMS = ("raw",) + AUX + CROSS
TAGS = ("trial", "k", "seed", "assigned", "folds", "raw_hash", "code", "selection", "neural")
OUT = FOLDER / "scores"


# ---- Compute each trajectory exactly once for all its output-side controls
def _treatment(
    heads: list[Head], target: Tensor, seen: Tensor, order: Tensor, data: dict,
) -> tuple[list[Tensor], list[Tensor], Tensor, dict]:
    score = Readout(data["z"].cuda(), data["m"].cuda())
    direct = data["out"].cuda()
    if (data["evidence"] != fingerprint(score.logits, score.parts) or data["direct"] != fingerprint(direct)
            or score.parts.size(2) != 5 or not torch.equal(order.sort().values, torch.arange(len(target), device="cuda"))):
        raise ValueError("Invalid field content or order")
    field = recipe.categorical(seen, target, score, order)
    writes, offsets, costs, trace = [], [], {}, []
    for j, head in enumerate(heads):
        h = head.ctx.hidden[0]
        offset = prior(head.mapping[seen], head.mapping[target], head.table.c)
        before = fingerprint(h, head.mapping, head.raw, field.scores, order)
        with phase(costs, f"head{j}"):
            d = recipe.update(h, field)
        evaluated = head.ctx.evaluate(d[None])
        if (evaluated.key != head.ctx.key or evaluated.k != len(target) or evaluated.cost != head.ctx.cost
                or before != fingerprint(h, head.mapping, head.raw, field.scores, order)):
            raise ValueError("Mutable support or view")
        writes.append(evaluated.logits)
        offsets.append(offset)
        trace.append(dict(before=before, shift=fingerprint(offset), update=fingerprint(d),
                          changed=fingerprint(evaluated.logits)))
    info = {key: data[key] for key in ("limit", "scope", "splits", "costs", "trees", "evidence", "direct")}
    info.update(write=costs, trace=trace)
    return writes, offsets, direct, info


def _predict(
    meta: dict, views: list, y: Tensor, trial: int, bank: dict, ref: dict,
) -> tuple[dict, dict]:
    seed = bench._seed(meta["dataset"], meta["split"], trial)
    choice = select(views[0][0].x.float(), y, seed)
    ids = choice.ids
    order = receiver_order(ids, seed)
    heads = open_heads(views, ids)
    raw = collapse(heads)
    row = dict(trial=trial, k=len(ids), seed=seed, assigned=fingerprint(ids), folds=fingerprint(order),
               code=fingerprint(*(h.mapping for h in heads)), selection=int(choice.matrix), raw_hash=fingerprint(raw),
               neural=sum(sum(h.ctx.cost.values()) for h in heads))
    if any(ref[k] != row[k] for k in TAGS) or ref["direct_weight"] != recipe.CLASS_WEIGHT:
        raise ValueError("Native baseline, cost or support not identical to main study")
    if (not torch.equal(ids.cpu(), bank["ids"]) or not torch.equal(order.cpu(), bank["order"])
            or any(row[k] != bank[k] for k in ("trial", "k", "seed", "assigned", "folds"))
            or row["selection"] != bank["bins"]):
        raise ValueError("Different dose bank identity")
    shifts, outputs, writes, info = {}, {}, {}, {}
    for tag, scope in scopes(ids, len(y), seed).items():
        if len(scope) != bank[tag]["limit"] or fingerprint(scope) != bank[tag]["scope"]:
            raise ValueError("Changed read population")
        writes[tag], shifts[tag], outputs[tag], info[tag] = _treatment(heads, y[ids], y[scope], order, bank[tag])
    logits = dict(raw=raw)
    for o in SCOPES:
        # Fix the same prior, native marginal decoder, direct score and scalar weight
        # across every contrast in a column, including the no-write baseline.
        plain = [h.raw + v for h, v in zip(heads, shifts[o], strict=True)]
        logits[o+"_direct"] = outputs[o]
        logits[o+"_prior"] = collapse(heads, plain)
        logits[o+"_late"] = decode(heads, plain, outputs[o], recipe.CLASS_WEIGHT)
        for w in SCOPES:
            values = [z + v for z, v in zip(writes[w], shifts[o], strict=True)]
            name = o+"_proposed" if w == o else f"w{w[1:]}_o{o[1:]}"
            logits[name] = decode(heads, values, outputs[o], recipe.CLASS_WEIGHT)
            if w == o:
                logits[o+"_write"] = collapse(heads, values)
        if info[o]["direct"] != fingerprint(outputs[o]):
            raise ValueError("Mutable output-side evidence")
    hashes = {name: fingerprint(v) for name, v in logits.items()}
    if (hashes["p25_prior"] != row["raw_hash"] or hashes["p100_prior"] != ref["hashes"]["prior"]
            or fingerprint(collapse(heads)) != row["raw_hash"] or set(logits) != set(ARMS)
            or not all(torch.isfinite(z).all() for z in logits.values())):
        raise ValueError("Invalid endpoints")
    row.update(hashes=hashes, doses=info, weight=recipe.CLASS_WEIGHT)
    return logits, row


# ---- Outcomes enter here only after the complete factorial has been built
def evaluate(idx: int, task: tuple) -> dict:
    """Recreate the native path independently of the primary evaluation."""
    meta, old, y, classes, truth = load_split(idx, *task)
    reference = json.loads((PRIMARY / f"{idx}.json").read_text())
    views = encoded(old, y, len(classes))
    rows = []
    with fixed_codes() if meta["c"] > 10 else nullcontext():
        for trial, ref in zip(SEEDS, reference["rows"], strict=True):
            bank = torch.load(bank_file(idx, trial), weights_only=True, map_location="cpu")
            if reference["meta"] != meta or bank["meta"] != meta:
                raise ValueError("Different split or preprocessing")
            with restricted(meta["n"]*meta["c"] >= 1_000_000):
                logits, row = _predict(meta, views, y, trial, bank["row"], ref)
            row["metrics"] = _metrics(logits, truth, classes)
            rows.append(row)
            del logits, bank
    return dict(meta=meta, rows=rows)


@torch.no_grad()
def main() -> None:
    """Take matched bank triplets under a process lock. Leave incomplete split jobs for a later pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--watch", type=int, default=0, help="Seconds of inactivity before worker exits")
    args = parser.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    jobs, completed, errors = manifest(), 0, 0
    size = _costs(len(jobs))
    OUT.mkdir(exist_ok=True, parents=True)
    queue = sorted(args.indices or size, key=lambda i: -size[i][0])
    last = time.monotonic()
    with _bounded():
        while queue:
            waiting = []
            for i in queue:
                path = OUT / f"{i}.json"
                if path.exists():
                    continue
                if not (PRIMARY / path.name).exists() or not all(bank_file(i, t).exists() for t in SEEDS):
                    waiting.append(i)
                    continue
                with _claim(path.with_suffix(".lock")) as owned:
                    if path.exists() or not owned:
                        continue
                    start = time.monotonic()
                    print("begin", i, jobs[i][0]["dataset"], flush=True)
                    try:
                        result = evaluate(i, jobs[i])
                        temp = path.with_suffix(f".{os.getpid()}.tmp")
                        temp.write_text(json.dumps(result, allow_nan=False))
                        os.link(temp, path)
                        temp.unlink()
                        completed += 1
                        last = time.monotonic()
                        print("done", i, round(last - start, 2), flush=True)
                    except Exception:
                        traceback.print_exc()
                        errors += 1
                        if errors >= 3:
                            raise
                    torch.cuda.empty_cache()
            queue = waiting
            if not queue or time.monotonic() - last >= args.watch:
                break
            time.sleep(45)
    print("completed", completed, "errors", errors, "not_ready", len(queue))
    if errors:
        raise RuntimeError("See failures above")


if __name__ == "__main__":
    main()
