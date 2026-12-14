"""Explore output stability after the benchmark, using only the original development splits.

    PYTHONPATH=src:.:scripts python scripts/study_rars_dev_fusion.py --dest dev_guard_replay
    PYTHONPATH=src:.:scripts python scripts/study_rars_dev_fusion.py --local --dest dev_local_replay

The component vectors were frozen before test scoring. These new ways of
combining them were explored later. The study does not run on confirmation
or formal evaluation splits. Each input report must contain both original
development suites and a single view protocol.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_reg_data import SEEDS, Table, file_hash, inputs, outcomes, score, tasks
from _rars_reg_kernels import NEIGHBORS
from _rars_reg_reader import _combine
from _rars_reg_sources import _design, _features, evaluate_sources
from _rars_reg_review import check, review
from _rars_reg_run import Prediction, destination, experiment, read_result
from report_rars_regression import _export


# ---- Compare one omitted fit to the refit, never combine different support draws
def _corrections(
    early: np.ndarray,
    partial: np.ndarray,
    final: np.ndarray,
    risk: float,
) -> dict[str, np.ndarray]:
    """Use the two gated corrections within the same draw and deep pass."""
    check(early.ndim == 1 and early.shape == partial.shape == final.shape, "Different query populations")
    check(np.isfinite(risk) and risk >= 0, "Invalid training risk")
    a, b = partial - early, final - early
    agree = np.sign(a) == np.sign(b)
    agreement = np.divide(2 * a * b, a * a + b * b, out=np.zeros_like(a), where=agree & (a != 0))
    shared = np.minimum(np.abs(a), np.abs(b)) * np.sign(b) * agree
    change = b - shared
    half = np.clip(change, -.5 * risk, .5 * risk)
    cap = np.clip(change, -risk, risk)
    twice = np.clip(change, -2. * risk, 2. * risk)
    damp = risk / np.hypot(change, max(risk, np.finfo(float).tiny))
    return dict(
        frozen=final,
        omit=partial,
        midpoint=.5 * (partial + final),
        median=np.median(np.stack([early, partial, final]), axis=0),
        shrink=early + b * agreement,
        half=np.where(change == half, final, early + shared + half),
        cap=np.where(change == cap, final, early + shared + cap),
        twice=np.where(change == twice, final, early + shared + twice),
        soft=early + shared + change * damp,
    )


# ---- Local error and bias estimates, using only cross-fitted support scores
Local = dict[str, tuple[np.ndarray, np.ndarray]]
Cache = dict[tuple[str, str, int], tuple[Local, float]]


def _adjust(
    early: np.ndarray,
    reader: np.ndarray,
    frozen: np.ndarray,
    noise: np.ndarray,
    bias: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reweight shallow odds by the relative error variance, optionally adding a bias correction."""
    check(np.isfinite(noise).all() and (noise > 0.).all(), "Invalid relative noise")
    # Recover the already computed weight, with no second decoder pass.
    # Where both endpoints agree we leave the result alone in all arms.
    delta = reader - early
    alpha = np.divide(frozen - early, delta, out=np.zeros_like(frozen), where=delta != 0.)
    alpha = alpha.clip(0., 1.)
    scale = alpha + (1. - alpha) * noise
    calibrated = np.where(noise == 1., frozen, early + (frozen - early) / scale)
    return calibrated, frozen + alpha * bias, calibrated + alpha * bias / scale


@torch.no_grad()
def _residuals(x: torch.Tensor, query: torch.Tensor, errors: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Estimate relative MSE and a shrunken signed residual in an existing coordinate system."""
    check(len(x) == len(errors) and errors.ndim == 1 and len(x) >= 2, "Unpaired calibration rows")
    x, query = x.double(), query.double()
    k = min(len(x), NEIGHBORS)
    risk = errors.square().mean()
    if risk == 0.:
        return np.ones(len(query)), np.zeros(len(query))
    ratios, offsets = [], []
    for block in query.split(512):
        # Direct subtraction avoids catastrophic cancellation for high-offset scores.
        dist = torch.cdist(block, x, compute_mode="donot_use_mm_for_euclid_dist")
        selected = torch.argsort(dist, dim=1, stable=True)[:, :k]
        local = errors[selected]
        # Shrink the local second moment with one equally sized bank of global residuals.
        ratios.append(.5 + .5 * local.square().mean(1) / risk)
        mean = local.mean(1)
        var = local.var(1, correction=1) / k
        keep = mean.square() > var
        offsets.append(torch.where(keep, mean - var / torch.where(keep, mean, 1.), 0.))
    return torch.cat(ratios).cpu().numpy(), torch.cat(offsets).cpu().numpy()


# ---- Estimate the scale of local heterogeneity using training residuals alone
@torch.no_grad()
def _local_share(x: torch.Tensor, errors: torch.Tensor, order: torch.Tensor) -> float:
    """Regress squared errors on leave-one-out neighborhood contrasts within each receiving fold."""
    check(len(x) == len(errors) == len(order), "Wrong receiving folds")
    x, loss = x.double(), errors.double().square()
    cross, power = 0., 0.
    for fold in order.tensor_split(2):
        # Within a fold the same bank and combination estimated every prediction.
        # Neither the held-out row nor its neighbors supplied those weights.
        if len(fold) <= NEIGHBORS + 1:
            continue
        coords, label = x[fold], loss[fold]
        for start in range(0, len(fold), 512):
            target = coords[start:start + 512]
            dist = torch.cdist(target, coords, compute_mode="donot_use_mm_for_euclid_dist")
            index = torch.arange(len(target), device=x.device)
            dist[index, start + index] = torch.inf
            nearest = torch.argsort(dist, dim=1, stable=True)[:, :NEIGHBORS]
            actual = label[index + start]
            global_mean = (label.sum() - actual) / (len(fold) - 1)
            change = label[nearest].mean(1) - global_mean
            cross += float((change * (actual - global_mean)).sum())
            power += float(change.square().sum())
    return min(1., max(0., cross / power)) if power > 0. else 0.


@torch.no_grad()
def _neighborhoods(table: Table, pred: Prediction) -> tuple[Local, float]:
    """Replay only the omitted-bank read, and check its scores and RMSE against the frozen archive."""
    ids = pred.ids
    seed = pred.diagnostics["seed"]
    omitted = np.setdiff1d(np.arange(len(table.y)), ids)
    values, _ = evaluate_sources(table, omitted, ids, seed, "cuda")
    labels = torch.as_tensor(table.y[ids], dtype=torch.float64, device="cuda")
    order = torch.as_tensor(np.random.default_rng(seed + 143).permutation(len(ids)), device="cuda")
    z, _ = _combine(torch.stack(list(values.values()), 1), labels, order)
    z_train, z_query = z[:len(ids)], z[len(ids):]
    errors = labels - z_train
    risk = float(errors.square().mean().sqrt())
    check(np.isclose(risk, pred.diagnostics["risk"], rtol=1e-10, atol=1e-12), "Different training residuals")
    check(np.allclose(z_query.cpu().numpy(), pred.means["prior"], rtol=1e-10, atol=1e-12), "Different prior")
    a, b, ncat = _features(table, ids, ids[:0])
    x, q = _design(torch.tensor(a, device="cuda"), torch.tensor(b, device="cuda"), ncat)
    local = dict(signal=_residuals(z_train[:, None], z_query[:, None], errors), features=_residuals(x, q, errors))
    return local, _local_share(x, errors, order)


# ---- Load only validated development archives
def _evaluate(run: str, protocol: str, cache: Cache | None = None) -> pd.DataFrame:
    record = review(run)
    check(set(record.tables.suite) == {"tune", "dev"} and record.manifest["protocols"] == [protocol],
          "Development data only")
    hashes = record.files.set_index(["suite", "name", "split", "protocol", "part"]).sha256
    frame = record.tables.set_index(["suite", "name", "method"])
    rows = []
    for suite in ("dev", "tune"):
        for job in tasks(suite):
            check(job.split in {"dev", "val"}, "Unsupported split")
            plans = []
            table = None
            shares = []
            for part in map(str, SEEDS):
                path = destination(record.folder.parent, job, protocol, part)
                key = (suite, job.name, job.split, protocol, part)
                check(file_hash(path) == hashes.at[key], "Mismatched development archive")
                meta, pred = read_result(path)
                arm = pred.means
                if cache is None:
                    plans.append(_corrections(arm["write_only"], arm["no_refit"], arm["ours"], pred.diagnostics["risk"]))
                    continue
                source = (meta["data_sha"], meta["support_sha"], pred.diagnostics["seed"])
                if source not in cache:
                    if table is None:
                        table, digest = inputs(job)
                    check(meta["data_sha"] == digest, "Different training data or query features")
                    cache[source] = _neighborhoods(table, pred)
                estimates = dict(frozen=arm["ours"], omit=arm["no_refit"])
                local, share = cache[source]
                shares.append(share)
                for name, (noise, bias) in local.items():
                    variants = _adjust(arm["write_only"], arm["reader"], arm["ours"], noise, bias)
                    for change, values in zip(("risk", "bias", "both"), variants):
                        estimates[name + "_" + change] = values
                ratio, bias = local["features"]
                adaptive = np.maximum(1. + 2. * share * (ratio - 1.), np.finfo(float).eps)
                estimates["features_fit"] = _adjust(arm["write_only"], arm["reader"], arm["ours"], adaptive, bias)[0]
                plans.append(estimates)
            if cache is not None:
                print("Local estimates", protocol, job.name, len(cache), flush=True)
            truth = outcomes(job)
            reference = frame.at[(suite, job.name, "full"), "rmse"]
            check(reference > 0, "Zero baseline")
            row = dict(suite=suite, protocol=protocol, dataset=job.name, full_rmse=reference,
                       subset_rmse=frame.at[(suite, job.name, "subset"), "rmse"])
            for arm in plans[0]:
                scored = [score(plan[arm], truth) for plan in plans]
                error = float(np.mean([r["rmse"] for r in scored]))
                row[arm + "_rmse"] = error
                row[arm + "_r2"] = float(np.mean([r["r2"] for r in scored]))
                row[arm + "_ratio"] = error / reference
                row[arm + "_excess"] = 100 * max(0., error - reference) / max(error, reference)
                if arm in ("frozen", "omit"):
                    expected = frame.at[(suite, job.name, "ours" if arm == "frozen" else "no_refit"), "rmse"]
                    check(np.isclose(error, expected, atol=1.e-15, rtol=1.e-12), "Development mismatch")
            if shares:
                row["local_share"] = float(np.mean(shares))
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", required=True)
    parser.add_argument("--single", default="dev_lock1")
    parser.add_argument("--paper", default="dev_paper2")
    parser.add_argument("--local", action="store_true", help="Replay cross-fitted scores for local error estimates")
    args = parser.parse_args()
    cache = {} if args.local else None
    if cache is not None:
        torch.set_num_threads(3)
        torch.set_float32_matmul_precision("highest")
    single, paper = _evaluate(args.single, "single", cache), _evaluate(args.paper, "paper", cache)
    results = pd.concat([single, paper], ignore_index=True)
    rows = []
    for (suite, protocol), group in results.groupby(["suite", "protocol"]):
        for arm in (key[:-6] for key in group if key.endswith("_ratio")):
            error = group[arm + "_rmse"]
            ratio = group[arm + "_ratio"]
            rows.append(dict(suite=suite, protocol=protocol, method=arm, tables=len(group),
                             wins=int((error < group.frozen_rmse).sum()), ties=int((error == group.frozen_rmse).sum()),
                             wins_subset=int((error < group.subset_rmse).sum()), median=ratio.median(),
                             p90=ratio.quantile(.9), worst=ratio.max(), excess=group[arm + "_excess"].mean(),
                             r2=group[arm + "_r2"].mean()))
    summary = pd.DataFrame(rows)
    _export(experiment(args.dest), dict(tables=results, summary=summary),
            dict(code=file_hash(Path(__file__)), single=args.single, paper=args.paper, local=args.local,
                 single_hash=file_hash(experiment(args.single) / "report/manifest.json"),
                 paper_hash=file_hash(experiment(args.paper) / "report/manifest.json")))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
