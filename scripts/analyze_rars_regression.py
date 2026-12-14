"""Describe support sensitivity and error concentration after the main RARS study.

    python scripts/analyze_rars_regression.py --out paper_v2

Requires the complete blind inventory and its matching scored report. This
diagnostic changes no predictions or test membership. It never constructs
an ensemble across the three independently sampled support sets.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_reg_data import SEEDS, Task, file_hash, outcomes, tasks
from _rars_reg_review import DATASET, SPLIT, Report, check, review, verified
from _rars_reg_run import PROTOCOLS, SUITES, destination, read_result
from report_rars_regression import _export


# ---- Pairwise distances give the population variance across draws, without averaging predictions
BASES = ("full", "subset", "reader", "write_only", "late_only", "matched", "no_refit")


def _losses(values: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, float]:
    check(values.ndim == 2 and values.shape[1:] == truth.shape and len(values) > 0, "Unpaired query vectors")
    scale = truth.var()
    check(scale > 0 and np.isfinite(scale) and np.isfinite(values).all(), "Require finite data and varying target")
    squared = ((values - truth) ** 2).mean(axis=0) / scale
    dispersion = sum(float(np.square(a - b).mean()) for a, b in combinations(values, 2))
    return squared, dispersion / (len(values) ** 2 * scale)


def _contrast(after: tuple[np.ndarray, float], before: tuple[np.ndarray, float]) -> dict[str, float]:
    left, right = before[0], after[0]
    check(left.shape == right.shape and left.ndim == 1, "Different query populations")
    difference = left - right
    gains, harms = np.maximum(difference, 0.), np.maximum(-difference, 0.)
    q = len(difference)
    top = (q + 99) // 100

    def tail(v: np.ndarray) -> float:
        return float(np.partition(v, q - top)[-top:].sum() / q)

    return dict(q=q, top=top, frac_gain=float((difference > 0).mean()), frac_harm=float((difference < 0).mean()),
                gain=float(gains.mean()), harm=float(harms.mean()), top_gain=tail(gains), top_harm=tail(harms),
                baseline_variance=before[1], ours_variance=after[1], variance_reduction=before[1] - after[1],
                r2_delta=float(difference.mean()))


# ---- Only fixed outputs are admitted. Re-check the archive and score hashes before analysis.
def _vectors(folder: Path, task: Task, protocol: str, hashes: pd.Series) -> dict[str, np.ndarray]:
    samples = {arm: [] for arm in (*BASES, "ours")}
    for part in ["reference", *map(str, SEEDS)]:
        path = destination(folder, task, protocol, part)
        check(file_hash(path) == hashes.at[task.suite, task.name, task.split, protocol, part], "Changed prediction")
        _, result = read_result(path)
        for arm in samples:
            if (arm == "full") == (part == "reference"):
                samples[arm].append(np.asarray(result.means[arm], dtype=np.float64))
    return {arm: np.stack(rows) for arm, rows in samples.items()}


def _table_rows(main: Report) -> pd.DataFrame:
    folder = main.folder.parent
    blind, _ = verified(folder / "blind", ("files",))
    check(blind["check_only"] and blind["artifacts"]["files.csv"] == main.manifest["artifacts"]["files.csv"],
          "Predictions differ from the blind inventory")
    check(main.manifest["out"] == main.manifest["reference"] and main.manifest["files"] == 3920,
          "Expected primary study")
    hashes = main.files.set_index([*SPLIT, "protocol", "part"]).sha256
    scores = main.scores.groupby([*SPLIT, "protocol", "method"]).r2.mean()
    rows = []
    for suite in SUITES:
        for task in tasks(suite):
            for protocol in PROTOCOLS:
                values = _vectors(folder, task, protocol, hashes)
                y = outcomes(task)
                losses = {arm: _losses(v, y) for arm, v in values.items()}
                for arm, (err, _) in losses.items():
                    previous = scores.at[suite, task.name, task.split, protocol, arm]
                    check(abs(1. - err.mean() - previous) < 1e-10, "Prediction or target is inconsistent")
                for arm in BASES:
                    detail = _contrast(losses["ours"], losses[arm])
                    rows.append(dict(suite=suite, name=task.name, protocol=protocol, vs=arm, **detail))
    data = pd.DataFrame(rows)
    check(len(data) == 490 * 2 * len(BASES), "Missing official split")
    return data.groupby([*DATASET, "vs"]).mean().reset_index()


def validate_loss_report(data: pd.DataFrame, main: Report) -> None:
    """Validate nonnegative contributions, per-table pairing and additive identities."""
    scores = main.tables.pivot(index=DATASET, columns="method", values="r2").sort_index()
    check(set(data.vs) == set(BASES), "Missing diagnostic contrast")
    fields = ["gain", "harm", "top_gain", "top_harm", "baseline_variance", "ours_variance", "frac_gain", "frac_harm"]
    check((data[fields] >= 0).all().all() and (data.frac_gain + data.frac_harm <= 1. + 1e-12).all(), "Invalid losses")
    check((data.top_harm <= data.harm + 1e-12).all() and (data.top_gain <= data.gain + 1e-12).all(), "Invalid tail")
    check(np.allclose(data.gain - data.harm, data.r2_delta, rtol=0, atol=1e-11), "Invalid decomposition")
    check(np.allclose(data.baseline_variance - data.ours_variance, data.variance_reduction, rtol=0, atol=1e-11),
          "Invalid dispersion")
    for arm, frame in data.groupby("vs"):
        contrast = frame.set_index(DATASET).sort_index()
        check(contrast.index.equals(scores.index), "Mismatched dataset inventory")
        check(np.allclose(contrast.r2_delta, scores.ours - scores[arm], rtol=0, atol=1e-10), "R2 mismatch")


# ---- Export only aggregate statistics, never individual queries or labels
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    run = review(parser.parse_args().out)
    dest = run.folder.parent / "diagnostics"
    check(not dest.exists(), "Already analyzed")
    data = _table_rows(run)
    validate_loss_report(data, run)
    _export(dest, dict(losses=data), dict(source=run.digest, auditor=file_hash(Path(__file__))))
    print(data[data.vs == "subset"].groupby(["suite", "protocol"]).mean(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
