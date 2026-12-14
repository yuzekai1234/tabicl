"""Training-only routing interventions, single-view regression.

    bash scripts/run_rars_unified.sh regpath 0 4 1 study_rars_reg_routes.py

The frozen original readout and a single fixed vector of fusion weights
are shared over every counterfactual. Query targets are requested last.
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from _rars_reg_data import SEEDS, Table, Task, inputs, outcomes, score
from _rars_reg_model import Frozen, _stats, views
from _rars_reg_reader import Evidence, fuse, innovation
from _rars_reg_run import _claim, destination, read_result
from _rars_routes import ARMS, intervene
from compare_rars_regression import GAIN, RISK_SCALE
from study_rars_reg_bank import ROOT, atomic, recover, result_path, schedule


ARCHIVE = Path("/data/yzk/tableicl/rars_reg_1213")
OUT = ROOT / "reg_routes"


def reference(task: Task, protocol: str, trial: int | str, digest: str) -> object:
    """Read the frozen archived estimator only for identity checks and paired reporting."""
    tag = {"check": "check_v2", "tabarena": "paper_v2", "talent": "paper_v2"}.get(task.suite)
    if tag is None:
        tag = "dev_build1" if trial == "reference" else ("dev_lock1" if protocol == "single" else "dev_paper2")
    meta, pred = read_result(destination(ARCHIVE / tag, task, protocol, str(trial)))
    if meta["data_sha"] != digest:
        raise ValueError("Mismatched prior input digest")
    return pred


def gain(table: Table, ids: np.ndarray, read: Evidence) -> float:
    """Use the original, training-only risk attenuation."""
    scale = table.y[ids].std() or 1.
    return float(-GAIN * np.expm1(-read.risk / (RISK_SCALE * scale)))


# ---- The common route experiment is agnostic about the regression head
@torch.no_grad()
def _predict(
    engine: Frozen, table: Table, ids: np.ndarray, read: Evidence, unified: bool = False,
) -> tuple[dict, dict]:
    view, = views(table, ids)
    ctx = engine.encode(view)
    k = ctx.k
    z = read.coordinates(view.mean, view.scale)
    if unified:
        import _rars_rei_recipe as recipe

        signal = recipe.continuous(view.mean, view.scale, read, recipe.confidence(table.y[ids], read))
        d = recipe.update(ctx.hidden[0], signal, lam=recipe.REAL_LAMBDA)[None]
    else:
        d = gain(table, ids, read) * innovation(ctx.hidden, z, read.order)[0]
    off = torch.cat((ctx.active, ctx.hidden[:, k:]), 1)
    on = (off.float() + d).to(off.dtype)
    moments = torch.stack((view.y, view.y.square()), -1)
    outputs, record = intervene(engine.model.icl_predictor, off, on, k, moments, lambda x: x[0, k:].float())
    means, widths = {}, {}
    for name, quantiles in outputs.items():
        means[name] = view.restore(_stats(quantiles))
        widths[name] = quantiles.std(dim=-1).double().cpu().numpy() * view.scale
    for endpoint, step in zip(("off", "on"), (None, d)):
        expected, spread = ctx.statistics(step)
        if not (np.array_equal(expected, means[endpoint]) and np.array_equal(spread, widths[endpoint])):
            raise ValueError(("Native endpoint mismatch", endpoint))
    results = {"only/" + k: v for k, v in means.items()}
    for donor in ("off", "on"):
        weight = recipe.weight(widths[donor], read) if unified else fuse(means[donor], widths[donor], read)[1]
        for name, value in means.items():
            results[donor + "/" + name] = value + weight * (read.refit - value)
    for name, value in means.items():
        pred = (recipe.combine(value, recipe.weight(widths[name], read), read)
                if unified else fuse(value, widths[name], read)[0])
        results["adaptive/" + name] = pred
    return results, record


def _measure(
    table: Table, task: Task, trial: int, ids: np.ndarray, values: dict, record: dict, digest: str,
    unified: bool = False,
) -> dict:
    old = reference(task, "single", trial, digest)
    assert np.array_equal(old.ids, ids)
    for new, existing in (("only/off", "subset"), ("only/on", "write_only"), ("off/off", "late_only"),
                          ("on/on", "ours"), ("on/off", "matched")):
        if unified and new != "only/off":
            continue
        if not np.array_equal(values[new], old.means[existing]):
            err = np.max(np.abs(values[new] - old.means[existing]))
            raise ValueError(("Unexpected historical mismatch", new, existing, err))
    # Targets enter only here, never in the probe.
    truth = outcomes(task)
    scores = {name: score(p, truth) for name, p in values.items()}
    if unified:
        dev = torch.load(result_path(ROOT / "rf04", task, trial), map_location="cpu", weights_only=True)
        for label, ref in (("off/off", "late"), ("off/on", "off"), ("on/off", "matched"), ("on/on", "on")):
            if scores[label] != dev["scores"][ref + "/unit_floor128"]:
                raise RuntimeError(("Development endpoint mismatch", label, task.name))
    k = len(ids)
    positions = record["ids"].cpu().numpy()
    query = positions[positions >= k] - k
    mean, std = table.y[ids].mean(), table.y[ids].std() or 1.
    y = torch.as_tensor((np.r_[table.y[ids], truth][positions] - mean) / std, device="cuda").float()
    base, move = record.pop("base_mass"), record.pop("mass")
    record["initial"] = -(y.square() - 2 * y * base[..., 0] + base[..., 1])
    record["target"] = 2 * y * move[..., 0] - move[..., 1]
    loss = np.stack([((values["off/" + a][query] - truth[query]) / std) ** 2 for a in ARMS])
    record["gain"] = torch.from_numpy(loss[0:1] - loss)
    return dict(diagnostic={key: v.cpu() for key, v in record.items()}, scores=scores,
                meta=dict(suite=task.suite, dataset=task.name, trial=trial, n=len(table.y), q=len(truth), k=k))


def main() -> None:
    """Run identical counterfactuals on development data only."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", nargs="+", type=int, default=SEEDS, choices=SEEDS)
    p.add_argument("--limit", type=int)
    p.add_argument("--unified", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    engine = Frozen()
    errors = 0
    for task, trial in schedule(["internal"], tuple(args.trials))[:args.limit]:
        path = result_path(ROOT / "reg_uroutes" if args.unified else OUT, task, trial)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            continue
        with _claim(path.with_suffix(".lock")) as owned:
            if not owned or path.exists():
                continue
            start = time.time()
            try:
                table, digest = inputs(task)
                ids, read, _, _ = recover(table, digest, task, trial)
                values, record = _predict(engine, table, ids, read, args.unified)
                atomic(_measure(table, task, trial, ids, values, record, digest, args.unified), path)
                print(task.suite, task.name, trial, round(time.time() - start, 2), flush=True)
            except Exception:
                traceback.print_exc()
                errors += 1
                if errors >= 3:
                    break
    if errors:
        raise RuntimeError("See failures above")


if __name__ == "__main__":
    main()
