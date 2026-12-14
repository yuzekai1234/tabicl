"""Paired FFN and depth interventions on the original regression writing rule.

    bash scripts/run_rars_unified.sh upulse 0 6 1 study_rars_reg_pulse.py
"""

from __future__ import annotations

import time

import numpy as np
import torch

from _rars_pulse import pulse
from _rars_reg_data import Table, inputs, outcomes, score
from _rars_reg_model import Frozen, _stats, views
from _rars_reg_reader import Evidence, fuse, innovation
from _rars_reg_run import _claim
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule
from study_rars_reg_routes import gain, reference


@torch.no_grad()
def _predict(engine: Frozen, table: Table, ids: np.ndarray, read: Evidence) -> dict:
    view, = views(table, ids)
    ctx = engine.encode(view)
    z = read.coordinates(view.mean, view.scale)
    d = gain(table, ids, read) * innovation(ctx.hidden, z, read.order)[0]
    k = ctx.k
    off = torch.cat((ctx.active, ctx.hidden[:, k:]), 1)
    on = (off.float() + d).to(off.dtype)
    _, sd = ctx.statistics()
    answers = pulse(engine.model.icl_predictor, off, on, k, lambda x: view.restore(_stats(x[0, k:])))
    for name, value in list(answers.items()):
        answers["fixed_" + name] = fuse(value, sd, read)[0]
    return answers


def main() -> None:
    """Use a single vector of pre-write fusion coefficients for all routes."""
    torch.set_num_threads(3)
    engine = Frozen()
    for task, trial in schedule(["internal"]):
        path = result_path(ROOT / "reg_pulse", task, trial)
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            continue
        with _claim(path.with_suffix(".lock")) as owned:
            if not owned or path.exists():
                continue
            start = time.time()
            table, digest = inputs(task)
            ids, read, _, _ = recover(table, digest, task, trial)
            answers = _predict(engine, table, ids, read)
            old = reference(task, "single", trial, digest)
            for new, prev in (("off", "subset"), ("on", "write_only"), ("fixed_off", "late_only")):
                assert np.array_equal(answers[new], old.means[prev])
            truth = outcomes(task)
            scores = {name: score(p, truth) for name, p in answers.items()}
            atomic(dict(scores=scores, suite=task.suite, dataset=task.name, n=len(table.y), trial=trial), path)
            print(task.suite, task.name, trial, round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    main()
