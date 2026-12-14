"""Measure single-arm costs of matching both query projections on A800.

    bash scripts/run_rars_unified.sh ufwork1 4 4 1 study_rars_fold_work.py --out fold_work

Run on cached training inputs, access no validation labels. Count a standalone
implementation which recomputes two calibrators, including the consistency
check on their scores. All support and query positions remain unchanged.
"""

from __future__ import annotations

import argparse
import json
from math import sqrt
import os
from pathlib import Path
import traceback

import torch
from torch import Tensor

import _rars_lab as lab
import _rars_rei_recipe as recipe
from _rars_frame_write import walsh
from _rars_matched_folds import Queries, _Balance, candidates, categorical
from _rars_population import context
from _rars_prune import read
from _rars_reg_run import _claim, fingerprint
from _rars_unified import EvidenceField, _inverse, _ridge
from compare_selective_paper import _bounded
from study_rars_joint_rei import ordered_views
from study_rars_omission import augment
from study_rars_reg_bank import ROOT
from study_rars_value import phase


FILES = ("_rars_matched_folds.py", "_rars_unified.py", "_rars_rei_recipe.py", "_rars_value_fit.py",
         "study_rars_value.py", "study_rars_fold_work.py", "study_rars_functional.py")
SUFFIXES = ("1", "2", "3", "b1", "b2", "b3")


# ---- Single-pass implementation. Directly compare to the intervention driver's locations.
def update(hidden: Tensor, field: EvidenceField, queries: Queries) -> Tensor:
    """Return one matched displacement with unchanged support rows."""
    with torch.autocast(hidden.device.type, enabled=False):
        t, h, k = field.scores.float(), hidden.float(), len(field.order)
        a, b = field.order.tensor_split(2)
        r = h[:k].norm().clamp_min(1.e-6)/sqrt(k)
        x = h/r
        frame = walsh(t.size(1), x.size(1), h.device, recipe.SEED)
        scale = recipe.STEP*field.confidence*r
        output, targets = torch.empty_like(h), []
        for i, ref in enumerate((a, b, slice(k))):
            center, offset = x[ref].mean(0), t[ref].mean(0)
            slope = _ridge(x[ref]-center, t[ref]-offset)
            inverse = _inverse(slope, frame, recipe.LAMBDA)
            if i < 2:
                residual = t[ref]-offset-(x[ref]-center)@slope
                output[ref] = (residual@inverse)*scale
            values = queries.main[i] if i < 2 else t[k:]
            residual = values.float()-offset-(x[k:]-center)@slope
            targets.append((residual@inverse)*scale)
        balance = _Balance((output[a], output[b]))
        output[k:] = balance.apply(targets[-1], (targets[0], targets[1]))
        return output


def _measure(idx: int, suffix: str, data: dict, model: torch.nn.Module, temp: float) -> dict:
    i = suffix[-1]
    pop, shell = (("reppop", "rnested") if suffix.startswith("b") else ("population", "shells"))
    u, y, order, *parts = context(data, pop+i, idx)
    augment(data, idx, "fold_work", shell+i, parts)
    design = list(read(*parts, "GC+NV+EBH+R", "both"))
    references = data["views"]
    raw = sum(item["raw"][:, item["mapping"]] for item in references)
    vs = ordered_views(list(lab.unpack(data, model, temp)), data, model, raw)
    bill = {}
    with phase(bill, "common"):
        score = recipe.calibrate(y, u, order, design)
        field = recipe.categorical(data["labels"], y, score, order)
    with phase(bill, "extra"):
        queries = categorical(data["labels"], y, u, score, field, design)
    for j, view in enumerate(vs):
        h = view.h[0]
        with phase(bill, f"base{j}"):
            base = recipe.update(h, field)
        with phase(bill, f"joint{j}"):
            actual = update(h, field, queries)
        expected = dict(candidates(h, field, queries, recipe.LAMBDA, []))
        if not torch.equal(expected["old"], base) or not torch.equal(expected["matched"], actual):
            raise ValueError("Different standalone or original displacement")
    names = ("suite", "dataset", "trial", "n", "q", "k", "c", "holdout", "seed", "assigned", "key")
    return dict(views=len(vs), bill=bill, **{name: data["meta"][name] for name in names})


def _one(idx: int, suffix: str, model: torch.nn.Module, temp: float) -> dict:
    panel = ("repbin" if suffix.startswith("b") else "bins")+suffix[-1]
    data = torch.load(lab.RUNS / panel / f"{idx}.pt", weights_only=True, map_location="cuda")
    with lab.large_fit(data["meta"]):
        return _measure(idx, suffix, data, model, temp)


def _entry(
    folder: Path, code: str, index: int, suffix: str, model: torch.nn.Module, temp: float,
) -> None:
    path = folder / f"{suffix}_{index}.json"
    if path.exists():
        info = json.loads(path.read_text())
        if (info["worker"], info["index"], info["suffix"]) != (code, index, suffix):
            raise ValueError("Inconsistent existing receipt")
        return
    with _claim(path.with_suffix(".lock")) as owned:
        if not owned or path.exists():
            return
        result = _one(index, suffix, model, temp)
        info = dict(index=index, suffix=suffix, worker=code, **result)
        tmp = path.with_suffix(f".{os.getpid()}.partial")
        with tmp.open("x") as stream:
            json.dump(info, stream, sort_keys=True, allow_nan=False)
        os.link(tmp, path)
        tmp.unlink()
        print("done", index, suffix, flush=True)


@torch.no_grad()
def main() -> None:
    """Replay shape-matched training inputs including coded multiclass heads."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Expected a named output")
    torch.set_num_threads(2)
    folder = ROOT / args.out
    folder.mkdir(exist_ok=True)
    worker = fingerprint(FILES)
    model, temp = lab.frozen()
    failures = 0
    with _bounded():
        for idx in range(238):
            for suffix in SUFFIXES:
                if args.pilot and not (idx in (0, 1, 237) and suffix in ("1", "b1")):
                    continue
                try:
                    _entry(folder, worker, idx, suffix, model, temp)
                except Exception:
                    print("failed", idx, suffix, flush=True)
                    traceback.print_exc()
                    failures += 1
                    if failures >= 2:
                        raise
                torch.cuda.empty_cache()
    if failures:
        raise RuntimeError(("Missing receipts", failures))


if __name__ == "__main__":
    main()
