"""Blind nested evidence for the joint classification treatment on A800.

    bash scripts/run_rars_unified.sh ua1 4 4 2 study_rars_union_banks.py

Compare against the old budget, selection and fold certificates. Use the same
two-stage split at every dose, and the five measurements of the locked model.
Only the trees at the all-row refit have previously cached predictions.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import time
import traceback
import warnings

import torch
from torch import Tensor

from _rars_compact_score import VARIANTS, _groups, metric
from _rars_evidence_transform import regularize
from _rars_reg_run import _claim
from _rars_shells import cells
from _rars_value_access import fold_indices, scopes
from _rars_value_fit import estimate
from _rars_value_read import TreeWork, Work, measurements
from _rars_value_selection import select
from compare_selective_paper import SEEDS, _bounded, bench
from study_rars_compact import _cache, _costs
from study_rars_reg_bank import atomic
from study_rars_value import BASE, fingerprint, load_split, manifest, packed, phase, receiver_order, restricted

FOLDER = BASE / "union_access"
BANKS = FOLDER / "banks"


# ---- The only inputs here are permitted training rows and unlabeled destinations.
def _measure(
    x: Tensor, y: Tensor, dest: Tensor, c: int, seed: int, bill: Work, tree: dict | None = None,
) -> list[Tensor]:
    values = measurements(x, y, dest, c, seed, "GCEBR", bill)
    values.update(metric(x, y, dest, c, seed, ordered=True))
    values["H"] = cells(x, y, dest, c)["H"]
    if tree is not None:
        if (tree["fit"], tree["dest"], tree["features"]) != (len(x), len(dest), fingerprint(x, y, dest)):
            raise ValueError("Different tree input")
        values.update({key: v.cuda() for key, v in tree["values"].items()})
    elif torch.all(y == y[0]) or (x.amax(0) == x.amin(0)).all():
        p = torch.bincount(y, minlength=c).float() / len(y)
        for name, smooth in (("T", .001), ("X", .002)):
            v = (p + smooth / c).log()
            values[name] = (v - v.mean())[None, :, None].expand(len(dest), -1, -1)
    else:
        values.update(measurements(x, y, dest, c, seed, "TX", bill))
    return regularize(_groups(values, *VARIANTS["forest"]), "base_root")


def restricted_read(
    x: Tensor,
    y: Tensor,
    query: Tensor,
    active: Tensor,
    order: Tensor,
    c: int,
    seed: int,
    cached: dict | None = None,
) -> dict:
    """Split the opposite half into training and calibration. Never use recipient labels."""
    k, q = len(active), len(query)
    bill = Work() if cached is None else Work(**{key: TreeWork(**v) for key, v in cached["trees"].items()})
    costs, certificates = {}, []
    with phase(costs, "refit"):
        final = _measure(x, y, query, c, seed, bill, cached)
    if cached is not None:
        cost = Counter(costs["refit"])
        cost.update(cached["cost"])
        costs["refit"] = dict(cost)
    z, m = x.new_zeros(k + q, c), x.new_zeros(k + q, c, len(final))
    output = x.new_zeros(q, c)
    for no, (fit, cal, recv, extra) in enumerate(fold_indices(active, order, len(y))):
        with phase(costs, f"fit{no}"):
            dest = torch.cat((x[active[cal]], x[active[recv]], query))
            obs = _measure(x[fit], y[fit], dest, c, seed, bill)
        with phase(costs, f"cal{no}"):
            a = [v[:len(cal)] for v in obs]
            b = [torch.cat((v[len(cal):], n)) for v, n in zip(obs, final, strict=True)]
            omitted = torch.bincount(y[extra], minlength=c)
            seen = torch.bincount(y[fit], minlength=c) - omitted + torch.bincount(y[active[cal]], minlength=c)
            population = omitted + seen * (k / (k - len(recv)))
            score, parts = estimate(a, y[active[cal]], population, b)
        z[recv], m[recv] = score[:len(recv)], parts[:len(recv)]
        z[k:] += .5 * score[len(recv):-q]
        m[k:] += .5 * parts[len(recv):-q]
        output += .5 * score[-q:]
        certificates.append(dict(fit=len(fit), cal=len(cal), recv=len(recv),
                                 partitions=fingerprint(fit, active[cal], active[recv])))
        del obs, a, b, score, parts
    if not torch.isfinite(output).all():
        raise ValueError("Nonfinite refit")
    return dict(**packed(z, m), out=output.cpu(), direct=fingerprint(output), limit=len(y),
                costs=costs, trees=asdict(bill), splits=certificates)


# ---- Match the earlier experimental design without reusing its logits or scores.
def bank_file(idx: int, trial: int) -> Path:
    """Use a separate queue per trial of each split."""
    return BANKS / f"{idx}_{trial}.pt"


def _prepare(idx: int, task: tuple, trial: int, wide: bool) -> dict:
    meta, old, y, _, _ = load_split(idx, *task)
    previous = json.loads((BASE / "ratios" / f"{idx}.json").read_text())
    forest = torch.load(_cache(idx, 0 if wide else -1), weights_only=True, map_location="cpu")
    tree = forest["forest"][0]
    if previous["meta"] != meta or forest["meta"] != meta or tree["key"] != meta["features"]:
        raise ValueError("Inconsistent split or preprocessing")
    del forest
    t = old[0][0]
    x, q, c = t.x.float(), t.query.float(), meta["c"]
    seed = bench._seed(meta["dataset"], meta["split"], trial)
    choice = select(x, y, seed)
    ids = choice.ids
    order = receiver_order(ids, seed)
    ref = previous["rows"][list(SEEDS).index(trial)]
    certificate = dict(trial=trial, seed=seed, assigned=fingerprint(ids), folds=fingerprint(order),
                       k=len(ids), bins=int(choice.matrix))
    if any(ref[k] != v for k, v in certificate.items()):
        raise ValueError("Different rows or receiver order")
    row = dict(**certificate, ids=ids.cpu(), order=order.cpu())
    for tag, scope in scopes(ids, len(y), seed).items():
        active = torch.searchsorted(scope, ids)
        assert torch.equal(scope[active], ids)
        with restricted(len(y)*c >= 1_000_000):
            item = restricted_read(x[scope], y[scope], q, active, order, c, seed, tree if tag == "p100" else None)
        item.update(scope=fingerprint(scope))
        if any(item[k] != ref["scopes"][tag][k] for k in ("limit", "scope", "splits", "trees")):
            raise ValueError("Budget, folds or tree work changed")
        row[tag] = item
        print("bank", idx, trial, tag, flush=True)
    return dict(meta=meta, row=row)


@torch.no_grad()
def main() -> None:
    """Cache three matched doses together or publish none of them."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--indices", type=int, nargs="+")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    jobs = manifest()
    shape = _costs(len(jobs))
    order = sorted(args.indices or shape, key=lambda i: -shape[i][0])
    queue = [(i, t) for t in SEEDS for i in order]
    BANKS.mkdir(parents=True, exist_ok=True)
    count = errors = 0
    with _bounded():
        for i, trial in queue[:args.limit]:
            path = bank_file(i, trial)
            if path.exists():
                continue
            with _claim(path.with_suffix(".lock")) as owned:
                if not owned or path.exists():
                    continue
                start = time.time()
                print("begin", i, trial, jobs[i][0]["dataset"], flush=True)
                try:
                    atomic(_prepare(i, jobs[i], trial, shape[i][1]), path)
                    count += 1
                    print("done", i, trial, round(time.time() - start, 2), flush=True)
                except Exception:
                    traceback.print_exc()
                    errors += 1
                    if errors == 3:
                        break
                torch.cuda.empty_cache()
    print("completed", count, "errors", errors)
    if errors:
        raise RuntimeError("Check failures above")


if __name__ == "__main__":
    main()
