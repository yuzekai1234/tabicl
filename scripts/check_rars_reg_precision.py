"""Bound score changes and isolate differences in public vs tiled regression predictions.

    python scripts/check_rars_reg_precision.py --out paper_v2

After the native comparison, apply the reverse triangle inequality to the
individual calls. For every discrepancy above the predeclared cutoff, rerun
with scoring labels masked and substitute only the column target projection.
No scores or predictions are replaced.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from _rars_reg_data import CHECKPOINT, SEEDS, Table, Task, file_hash, inputs, tasks
from _rars_reg_model import Frozen, View, _stats, views
from _rars_reg_review import Report, check, review, verified
from _rars_reg_run import destination, experiment, read_result, requested
from replay_rars_regression import mask_outcomes
from report_rars_regression import _export
from tabicl import TabICLRegressor
from tabicl._model import _tiled_context as tile
from tabicl._model.embedding import ColEmbedding


# ---- Worst possible RMSE change, in target units. Compare like for like, before averaging.
CUTOFF = 1.e-4
KEY = ["suite", "name", "split", "protocol"]
MATCH = KEY + ["trial", "method"]
TRACE = ["target_max", "hidden_rms", "expanded_hidden_rms", "head_rms", "archive_rms",
         "public_rms", "expanded_rms", "expanded_float_rms"]


def _bounds(calls: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    first = scores[scores.trial == str(SEEDS[0])]
    arm = first[first.method == "ours"][KEY + ["rmse"]].rename(columns={"rmse": "ours_rmse"})
    data = calls.merge(scores[MATCH + ["rmse"]], on=MATCH, validate="1:1")
    data = data.merge(arm, on=KEY, validate="m:1")
    check(len(data) == len(calls) and (data.rmse > 0).all(), "Missing or zero archived reference error")
    data["rmse_bound"] = data.scaled_rms * data.train_sd
    data["relative_pct"] = 100. * data.rmse_bound / data.rmse
    data["margin"] = data.rmse - data.ours_rmse
    data["resolved"] = data.margin.abs() > data.rmse_bound
    data["inspect"] = data.scaled_rms > CUTOFF
    return data


# ---- One change to the tiled path. Compute the label linear map at the public batch shape.
def _expanded(engine: Frozen, view: View) -> tuple[Tensor, float]:
    model, y = engine.model, view.y[None]
    width = engine.spec.groups(view.x.size(1))
    cls = model.row_interactor.num_cls
    projection = model.col_embedder.y_encoder
    shared = projection(y.unsqueeze(-1)).unsqueeze(1)
    expanded = projection(y[:, None].expand(-1, width + cls, -1).unsqueeze(-1))[:, cls:]
    maximum = float((shared - expanded).abs().max())
    original = tile._columns
    start = 0

    def replace_labels(col: ColEmbedding, features: Tensor, target: Tensor, *args: object) -> Tensor:
        nonlocal start
        end = start + features.size(1)
        check(torch.equal(target, shared), "Different shared projection")
        result = original(col, features, expanded[:, start:end], *args)
        start = end
        return result

    with patch.object(tile, "_columns", replace_labels):
        rows = tile.tiled_rows(model, view.x[None], y, engine.cfg, "fp32")
    check(start == width, "Missing feature groups")
    return rows, maximum


def _read(engine: Frozen, view: View, hidden: Tensor) -> Tensor:
    head = engine.model.icl_predictor
    k = len(view.y)
    labelled = head.prepare_repr_cache(hidden[:, :k].clone(), view.y[None])
    raw = head._icl_predictions_repr_cache(torch.cat([labelled, hidden[:, k:]], dim=1), k)
    return _stats(raw[0, k:])


def _rms(x: Tensor) -> float:
    return float(x.double().square().mean().sqrt())


@torch.no_grad()
def _trace(table: Table, ids: np.ndarray, count: int, expected: np.ndarray) -> dict[str, float]:
    public = TabICLRegressor(model_path=CHECKPOINT, allow_auto_download=False, use_amp=False, use_fa3=False,
                             batch_size=1, n_estimators=count, device="cuda", n_jobs=3, kv_cache=False)
    public.fit(table.x.iloc[ids], table.y[ids])
    api = public.predict(table.query)
    data = public.ensemble_generator_.transform(public.X_encoder_.transform(table.query), mode="both")
    batches = ((x, y) for key in sorted(data) for x, y in zip(*data[key], strict=True))
    engine = Frozen()
    model, cfg, scaler = public.model_, public.inference_config_, public.y_scaler_
    per_view, normal, modified, restored = [], [], [], []
    for view, (x, y) in zip(views(table, ids, count), batches, strict=True):
        check(torch.equal(view.x.cpu(), torch.as_tensor(x).float()), "Different predictors")
        check(torch.equal(view.y.cpu(), torch.as_tensor(y).float()), "Different labels")
        check(view.mean == scaler.mean_[0] and view.scale == scaler.scale_[0], "Different scale")
        cols = model.col_embedder(view.x[None], y_train=view.y[None], mgr_config=cfg.COL_CONFIG)
        rows = model.row_interactor(cols, mgr_config=cfg.ROW_CONFIG).to(view.x.device)
        raw = model.icl_predictor(rows.clone(), y_train=view.y[None], mgr_config=cfg.ICL_CONFIG)
        head = _stats(raw[0]).to(view.x.device)
        context = engine.encode(view)
        other, label_delta = _expanded(engine, view)
        per_view.append([label_delta, _rms(rows - context.hidden), _rms(rows - other),
                         _rms(head - _read(engine, view, rows))])
        value = _read(engine, view, other)
        normal.append(context.predict())
        modified.append(view.restore(value))
        restored.append(scaler.inverse_transform(value.cpu().numpy().reshape(-1, 1)).ravel())

    unit = float(table.y[ids].std()) or 1.

    def distance(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square((a.astype(float) - b.astype(float)) / unit))))

    # Stage discrepancies are maxima over views. Prediction differences compare the final means.
    values = [*np.max(per_view, axis=0), distance(np.mean(normal, 0), expected), distance(api, expected),
              distance(np.mean(modified, 0), api), distance(np.mean(restored, 0), api)]
    return dict(zip(TRACE, values, strict=True))


def _investigate(main: Report, task: Task, protocol: str, trial: str, method: str) -> dict[str, float]:
    path = destination(main.folder.parent, task, protocol, trial)
    checksum = main.files.set_index(KEY + ["part"]).at[(task.suite, task.name, task.split, protocol, trial), "sha256"]
    check(file_hash(path) == checksum, "Changed archive")
    with mask_outcomes(task):
        table, digest = inputs(task)
        meta, pred = read_result(path)
        check(meta["data_sha"] == digest, "Mismatched inputs")
        return _trace(table, pred.ids, requested(task, protocol), pred.means[method])


# ---- Audit the evidence without re-running a model when publishing
def validate_trace(frame: pd.DataFrame, calls: pd.DataFrame, main: Report) -> None:
    """Reconcile all matched scores and verify coverage of threshold exceedances."""
    expected = _bounds(calls, main.scores)
    pd.testing.assert_frame_equal(frame[expected.columns], expected, check_dtype=False, check_exact=False,
                                  rtol=2.e-12, atol=1.e-15)
    values = frame.loc[frame.inspect, TRACE]
    check(frame.loc[~frame.inspect, TRACE].isna().all().all(), "Unexpected replay")
    check(np.isfinite(values).all().all() and (values >= 0).all().all(), "Incomplete trace")
    check((values.archive_rms < 1.e-9).all(), "Inconsistent reproduction of archived output")
    check(np.allclose(values.public_rms, frame.loc[frame.inspect, "scaled_rms"], atol=1.e-9), "Inconsistent API")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--report", default="precision")
    args = parser.parse_args()
    record = review(args.out)
    root = record.folder.parent
    target = root / experiment(args.report).name
    check(not target.exists(), "Use a fresh report name")
    _, native = verified(root / "native", ("native",))
    results = _bounds(native["native"], record.scores)
    results[TRACE] = np.nan
    torch.set_float32_matmul_precision("highest")
    for index, row in results[results.inspect].iterrows():
        task = next(t for t in tasks(row.suite, 1) if t.name == row["name"] and t.split == row.split)
        trace = _investigate(record, task, row.protocol, row.trial, row.method)
        results.loc[index, TRACE] = [trace[name] for name in TRACE]
        print(row["name"], row.protocol, row.method, trace, flush=True)
    validate_trace(results, native["native"], record)
    info = dict(source=record.digest, cutoff=CUTOFF, auditor=file_hash(Path(__file__)),
                native=file_hash(root / "native/manifest.json"))
    _export(target, dict(precision=results), info)
    print("Checked", len(results), "cases,", int(results.inspect.sum()), "detailed replays")


if __name__ == "__main__":
    main()
