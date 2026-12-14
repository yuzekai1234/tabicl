"""Secondary paired diagnostics for the locked classification benchmark.

    python scripts/report_rars_union_secondary.py --out results/value/union_secondary

Use after the main paper report. No model fits, hyperparameter searches or
access to query labels. Compare matched encoder histories, including Full.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_value_ledger import METRICS, digest
from report_rars_value import _datasets, _delta, compare, counts, reduce_draws, stability
from study_rars_union import ROOT, WEIGHTS

STABLE = [("initial", "raw"), ("full_sparse", "proposed"), ("frame_same", "proposed"),
          ("isometric", "proposed"), ("late", "isometric"), ("late", "proposed")]
PAIRS = STABLE + [("full_sparse", "late"), ("full_sparse", "write"), ("full_sparse", "raw"),
                  ("dictionary", "frame_same"), ("frame", "frame_same"), ("forest", "frame_same"),
                  ("initial", "prior"), ("write", "late"), ("direct", "late"), ("direct", "write"),
                  ("prior", "direct"), ("raw", "late")]
PAIRS.extend((f"late{w}", "proposed") for w in WEIGHTS)
PAIRS += [(a, "proposed") for a in ("no_frame", "no_native", "uncorrected", "flip", "shuffle")]


# ---- Direct, marginal and total effects on exactly the same contexts
def _terms(tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    grouped, individual = [], []
    for suite, name, sample, metrics in _datasets(tables):
        for metric in metrics:
            x, a, b, y = (_delta(sample, arm, metric) for arm in ("prior", "write", "late", "proposed"))
            effects = {
                "write_no_out": a-x, "write_with_out": y-b, "out_no_write": b-x, "out_with_write": y-a,
                "interaction": y-a-b+x, "average_write": .5*((a-x)+(y-b)),
                "average_out": .5*((b-x)+(y-a)), "total": y-x,
            }
            if not np.allclose(effects["average_write"]+effects["average_out"], effects["total"],
                               rtol=0., atol=1.e-12):
                raise ValueError("Paired decomposition mismatch")
            for key, values in effects.items():
                grouped.append(dict(suite=suite, band=name, metric=metric, term=key, tables=len(sample),
                                    delta=values.mean(), median=np.median(values), **counts(values)))
            if name == "all" or metric != "acc" and name in ("binary", "multi"):
                for j, dataset in enumerate(sample.dataset):
                    individual.append(dict(suite=suite, dataset=dataset, metric=metric,
                                           **{k: a[j] for k, a in effects.items()}))
    return pd.DataFrame(grouped), pd.DataFrame(individual)


def _per_table(tables: pd.DataFrame) -> pd.DataFrame:
    fields = ["suite", "dataset", "n", "q", "c", "splits", "k", "basis", "save_pct"]
    names = ("full", "full_sparse", "initial", "raw", "raw_legacy", "prior", "direct", "write", "late",
             "frame", "forest", "frame_same", "isometric", "proposed")
    result = tables[fields].copy()
    for arm in names:
        result[arm+"_score"] = [getattr(row, f"{arm}_{row.basis}") for row in tables.itertuples()]
        result[arm+"_acc"] = 100.*tables[arm+"_acc"]
    for arm in ("full", "full_sparse", "late", "isometric", "frame_same", "frame", "forest"):
        result["gain_"+arm] = (result.proposed_score-result[arm+"_score"])*np.where(result.basis == "logloss", -1., 1.)
        result["pp_"+arm] = result.proposed_acc-result[arm+"_acc"]
    return result


def main() -> None:
    """Check aggregation and publish signed table-level diagnostics and stability."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = ROOT / "report"
    raw = pd.read_csv(data / "draws.csv", dtype={"split": str}, float_precision="round_trip")
    if len(raw) != 4020:
        raise ValueError("All 4020 draws required")
    folds, tables = reduce_draws(raw)
    official = pd.read_csv(data / "tables.csv", float_precision="round_trip")
    if not tables[["suite", "dataset"]].equals(official[["suite", "dataset"]]):
        raise ValueError("Changed order")
    for name in ("proposed", "full", "late", "write", "raw", "initial", "isometric", "full_sparse"):
        for key in (*METRICS, "flops"):
            col = f"{name}_{key}"
            if not np.array_equal(official[col].to_numpy(), tables[col].to_numpy()):
                raise ValueError(("Historical summary drift", col))
    frames = dict(paired=compare(tables, PAIRS), primary=_per_table(tables))
    frames["interaction"], frames["effects"] = _terms(tables)
    frames["stability"], frames["persistence"] = stability(raw, folds, STABLE)
    args.out.mkdir(exist_ok=False)
    for k, frame in frames.items():
        frame.to_csv(args.out / f"{k}.csv", index=False)
    with (args.out / "checksums.txt").open("x") as fp:
        for f in sorted([*data.glob("*.csv"), *args.out.glob("*.csv")]):
            fp.write(f"{digest(f)}  {f}\n")
    print("complete", flush=True)


if __name__ == "__main__":
    main()
