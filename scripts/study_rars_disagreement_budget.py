"""Measure how much source dispersion corresponds to held-out error.

    bash scripts/run_rars_unified.sh rdisp1 4 1 1 study_rars_disagreement_budget.py --tag rdisp1 --input rf01
    bash scripts/run_rars_unified.sh rdisp2 4 1 1 study_rars_disagreement_budget.py --tag rdisp2 --input rf02

Reuse only the development predictions from the two locked arms. The score
function receives the hidden labels only after all forecasts are computed.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import inputs, outcomes, score
from _rars_disagreement_budget import calibration, rules
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import reference


# ---- One evaluation per draw and protocol. No access to official test sets.
def main() -> None:
    """Verify the four original branches before exporting the paired score archive."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--input", required=True, choices=("rf01", "rf02"))
    args = p.parse_args()
    if not args.tag.isidentifier() or args.tag in ("rf01", "rf02", "rf03", "rf04"):
        raise ValueError("Require an independent output name")
    torch.set_num_threads(2)
    for task, trial in schedule(["internal"]):
        path = result_path(ROOT / args.tag, task, trial)
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            continue
        record = torch.load(result_path(ROOT / args.input, task, trial), map_location="cpu", weights_only=True)
        table, digest = inputs(task)
        ids, read, basis, coeff = recover(table, digest, task, trial, "cpu")
        if digest != record["digest"] or record["trial"] != trial:
            raise ValueError("Different observations")
        old = reference(task, record["protocol"], trial, digest)
        np.testing.assert_array_equal(old.ids, ids)
        before, after = (tuple(t.numpy() for t in record["state"][key]) for key in ("off", "on"))
        scales = calibration(table.y[ids], read, basis.numpy(), coeff.numpy())
        info = scales.copy()
        values = {}
        for driver, src in (("off", before), ("on", after)):
            variants = rules(src[0], src[1], read, scales)
            for branch, endpoint in (("late" if driver == "off" else "matched", before), (driver, after)):
                for name, alpha in variants.items():
                    if not np.all((alpha >= 0.) & (alpha <= 1.)):
                        raise ValueError(("Invalid mixture", name))
                    values[branch+"/"+name] = recipe.combine(endpoint[0], alpha, read)
                    info[driver+"_"+name] = alpha.mean().item()
                values[branch+"/off"] = recipe.combine(before[0], variants["locked"], read)
                values[branch+"/old"] = values[branch+"/locked"]
        y = outcomes(task)
        scores = {key: score(x, y) for key, x in values.items()}
        tag = "rf03" if args.input == "rf01" else "rf04"
        previous = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
        for mode in ("late", "off", "matched", "on"):
            if scores[mode+"/locked"] != previous["scores"][mode+"/unit_floor128"]:
                raise ValueError(("Changed baseline", mode))
        atomic(dict(scores=scores, suite=task.suite, dataset=task.name, trial=trial, n=len(table.y),
                    protocol=record["protocol"], k=len(ids), mode="disagreement", diagnostics=info), path)
        print("done", task.name, trial, flush=True)


if __name__ == "__main__":
    main()
