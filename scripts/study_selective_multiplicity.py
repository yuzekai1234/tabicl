"""Check native exact compression coverage and a controlled repeat-injection experiment.

    RUNNER=study_selective_multiplicity GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a114_runs
    python scripts/study_selective_multiplicity.py --name a114_runs --summary st114_runs

The injection experiment is a numerical check only. Its class scores are
never used to infer real-data quality. Native compressed comparisons are
run only where the actual number of distinct (features, label) records
does not exceed half the supports. No padded or approximate groups.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import eval_clf as bench
from _selective_splits import LONGDEV
from benchmark_selective_scale import OFFICIAL, RESULTS, _tables
from study_selective_anchor import DeepLedger
from tabicl._model._anchor_weighted import LabeledRuns, weighted_view
from tabicl._model._tiled_context import tiled_logits
from tabicl.selective import AnchorClassifier


# ---- Compare SSMax length and group mass independently
LOGS = Path("/data/yzk/tabicl/logs/selective")
VARIANTS = ("full", "plain", "length", "column", "deep", "short", "both")


@torch.no_grad()
def _evaluate(
    model: AnchorClassifier, x: Tensor, labels: Tensor, query: Tensor, y: np.ndarray, real: bool,
) -> list[dict]:
    engine = model.engine_
    n = len(x)
    runs = LabeledRuns.build(x, labels)
    k = len(runs.ids)
    if (not torch.equal(x[runs.ids][runs.inverse], x)
            or not torch.equal(labels[runs.ids][runs.inverse], labels)):
        raise RuntimeError("Unfaithful grouping")
    original = engine.model_
    records = []
    for mode in VARIANTS:
        ids = torch.arange(n, device=x.device) if mode == "full" else runs.ids
        op = original
        if mode not in ("plain", "full"):
            masses = torch.ones_like(runs.counts) if mode == "length" else runs.counts
            op = weighted_view(
                original, masses, n if mode != "short" else None,
                columns=mode != "deep", deep=mode != "column",
            )

        def predict() -> Tensor:
            return tiled_logits(
                op, torch.cat((x[ids], query))[None], labels[ids][None],
                engine.inference_config_, engine.n_classes_, model.precision_,
            )[0] / engine.softmax_temperature

        torch.cuda.synchronize()
        start = time.perf_counter()
        logits, cost = DeepLedger(op.icl_predictor).measure(predict)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        depth = len(cost["calls"])
        if (cost["support"] != [len(ids)] * depth or cost["query"] != [len(query)] * depth
                or cost["calls"] != [1] * depth):
            raise RuntimeError("Wrong deep row count")
        order = next(iter(engine.ensemble_generator_.class_shuffles_.values()))[0]
        prob = logits.softmax(1).cpu().numpy()[:, order]
        if not np.isfinite(prob).all():
            raise RuntimeError("Nonfinite probabilities")
        if mode == "full":
            ref = prob
        quality = {}
        if real:
            classes = np.unique(np.concatenate((model.classes_, y)))
            quality = bench.metrics(y, model.classes_, prob, classes)
            if mode == "full":
                base = quality
            quality = dict(**quality, d_auc=100 * (quality["auc"] - base["auc"]),
                           d_logloss=quality["logloss"] - base["logloss"])
        diff = np.abs(prob - ref)
        records.append(dict(
            variant=mode, real=real, precision=model.precision_, n=n, distinct=k, q=len(query),
            k=len(ids), slots=sum(cost["support"]), pairs=sum(cost["pairs"]) + sum(cost["query_pairs"]),
            max_prob=float(diff.max()), mean_prob=float(diff.mean()),
            changed=int(np.sum(prob.argmax(1) != ref.argmax(1))), diagnostic_ms=ms, **quality,
        ))
    return records


@torch.no_grad()
def _measure(args: argparse.Namespace, name: str) -> tuple[dict, list[dict]]:
    _, train, y, queries, truth, _, _ = next(_tables(args, dict(dataset=name)))
    output = []
    for precision in ("first", "fp32"):
        clf = AnchorClassifier(
            OFFICIAL, active_rows=len(train), device="cuda:0", encoder=precision, use_amp=precision == "first",
        ).fit(train, y)
        x, labels, query = clf.support_, clf.labels_, clf._query(queries)
        runs = LabeledRuns.build(x, labels)
        n, k = len(labels), len(runs.ids)
        coverage = dict(dataset=name, n=n, k=k, ratio=k / n, max_count=int(runs.counts.max()))
        if 2 * k <= n:
            output.extend(_evaluate(clf, x, labels, query, truth, True))
        # Repeat randomly sampled supports after the standard training-only preprocessing.
        gen = torch.Generator(device=x.device).manual_seed(137)
        rows = torch.randperm(n, device=x.device, generator=gen)[:1024]
        counts = torch.randint(1, 14, (len(rows),), generator=gen, device=x.device)
        ids = torch.repeat_interleave(rows, counts)
        output.extend(_evaluate(clf, x[ids], labels[ids], query[:1024], truth[:1024], False))
    print(coverage, flush=True)
    return coverage, [dict(dataset=name, **item) for item in output]


# ---- Separate genuine and constructed ties
def _summarize(args: argparse.Namespace) -> None:
    if (LOGS / args.name / "exit_code").read_text().strip() != "0":
        raise ValueError("Run incomplete")
    src, dst = RESULTS / args.name, RESULTS / args.summary
    coverage = pd.concat([pd.read_csv(p) for p in sorted(src.glob("coverage_*.csv"))])
    results = pd.concat([pd.read_csv(p) for p in sorted(src.glob("prob_*.csv"))])
    expected = set()
    for row in coverage.itertuples():
        for real in (True, False) if 2 * row.k <= row.n else (False,):
            for mode in VARIANTS:
                for precision in ("first", "fp32"):
                    expected.add((row.dataset, real, mode, precision))
    keys = set(zip(results.dataset, results.real, results.variant, results.precision))
    if (set(coverage.dataset) != set(LONGDEV) or len(coverage) != len(LONGDEV)
            or expected != keys or len(results) != len(keys)):
        raise ValueError("Incomplete comparisons")
    dst.mkdir(exist_ok=False)
    coverage.to_csv(dst / "coverage.csv", index=False, mode="x")
    results.to_csv(dst / "tables.csv", index=False, mode="x")
    summary = results.groupby(["real", "precision", "variant"], as_index=False).agg(
        datasets=("dataset", "nunique"), maximum=("max_prob", "max"), mean=("mean_prob", "mean"),
        changes=("changed", "sum"), d_auc=("d_auc", "mean"), d_logloss=("d_logloss", "mean"),
    )
    summary.to_csv(dst / "summary.csv", index=False, mode="x")
    print("Checked", len(coverage), "natural row counts and", len(results), "forwards")


def main() -> None:
    """Evaluate eight native validation tables with one isolated GPU per shard."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--summary")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if (not all(re.fullmatch("[a-z0-9_]+", s) for s in (args.name, args.summary or args.name))
            or not 0 <= args.shard < args.shards <= len(LONGDEV)):
        p.error("Invalid folder or shard")
    if args.summary:
        _summarize(args)
        return
    args.suite, args.query_cap, args.train_cap = "longdev", 0, 0
    path = RESULTS / args.name
    path.mkdir(exist_ok=True)
    cover, results = [], []
    for name in LONGDEV[args.shard::args.shards]:
        row, records = _measure(args, name)
        cover.append(row)
        results.extend(records)
    pd.DataFrame(cover).to_csv(path / f"coverage_{args.shard:02d}.csv", index=False, mode="x")
    pd.DataFrame(results).to_csv(path / f"prob_{args.shard:02d}.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
