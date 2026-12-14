"""Post-prediction checks of fixed RARS classification arms and diagnostic geometry.

    python scripts/report_rars_value_review.py --out results/value/review

All geometry references completed logits. Do not select a deployed weight from
these fitted directions or interpret their losses as new out-of-sample scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_value_ledger import KEYS, METRICS, SCOPES, SEEDS
from report_rars_value import ROOT, UNIT, _delta, counts


# ---- Cross-check prediction archive and release data
def read(root: Path, access: bool) -> pd.DataFrame:
    """Load exactly three out-of-fold trials per original split."""
    name = "check_access" if access else "check_main"
    records = []
    for i in range(1340):
        rows = json.loads((root / name / f"{i}.json").read_text())
        if [r["trial"] for r in rows] != list(SEEDS) or any(r["idx"] != i for r in rows):
            raise ValueError(("Wrong trials", i))
        records.extend(rows)
    data = pd.DataFrame(records)
    if len(data) != 4020 or data.duplicated(["row_key", "trial"]).any() or not data.novel.between(1, data.q).all():
        raise ValueError("Incorrect split counts or empty unseen query block")
    return data


def validate(data: pd.DataFrame, release: pd.DataFrame) -> None:
    """Check standard official scores and count the actual number of prediction flips."""
    keys = [*KEYS, "idx", "trial", "features"]
    available = [k for k in data if k not in keys and k in release]
    frame = data.merge(release[keys + available], on=keys, suffixes=("", "_published"), validate="1:1")
    if len(frame) != 4020:
        raise ValueError("Missing record")
    for col in available:
        if not np.allclose(frame[col], frame[col+"_published"], atol=1.e-10, rtol=0.):
            raise ValueError(("Replay changed official scores", col))
    for tag in ([""] if "fixed" in frame else [p+"_" for p in SCOPES]):
        net = (frame[tag + "fixed"] - frame[tag + "broken"]) / frame.q
        if not np.allclose(net, frame[tag+"proposed_acc"] - frame[tag+"late_acc"], atol=1.e-12, rtol=0.):
            raise ValueError("Net flips do not explain the accuracy change")


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    """First average trials, then average within datasets. Never average test observations across datasets."""
    folds = data.groupby([*UNIT, "split"], as_index=False).mean(numeric_only=True)
    return folds.groupby(UNIT, as_index=False).mean(numeric_only=True)


# ---- Test rows that have no exact training counterpart
def subset(tables: pd.DataFrame, arms: list[str]) -> pd.DataFrame:
    """Report all eligible table pairs on a common set of queries."""
    result = []
    for suite, part in tables.groupby("suite"):
        for band, take, metric in [("all", part.n > 0, "acc"), ("binary", part.c == 2, "auc"),
                                    ("multi", part.c > 2, "logloss"), ("long", part.n >= 16384, "acc")]:
            sub = part[take]
            if sub.empty:
                continue
            for name in arms:
                new = _delta(sub, "novel_" + name, metric)
                base = _delta(sub, "novel_late", metric)
                full = _delta(sub, "novel_full", metric)
                old = _delta(sub, name, metric)
                keep = np.isfinite(new + base + full)
                if not keep.any():
                    continue
                result.append(dict(suite=suite, band=band, metric=metric, arm=name, tables=int(keep.sum()),
                                   score=new[keep].mean() * (-1 if metric == "logloss" else 1),
                                   change_vs_all=(new-old)[keep].mean(), vs_full=(new-full)[keep].mean(),
                                   vs_late=(new-base)[keep].mean(), **counts((new-base)[keep])))
    return pd.DataFrame(result)


def attribution(tables: pd.DataFrame) -> pd.DataFrame:
    """Two-term Shapley decomposition of the observed metric change, solely for interpretation."""
    records = []
    for suite, base in tables[tables.c <= 10].groupby("suite"):
        for band, mask, metric in [("all", base.n > 0, "acc"), ("binary", base.c == 2, "auc"),
                                   ("multi", base.c > 2, "logloss")]:
            part = base[mask]
            if not len(part):
                continue
            raw, total = (_delta(part, k, metric) for k in ("late", "proposed"))
            for tag in ("weight", "span"):
                alone, rest = (_delta(part, k, metric) for k in (tag, tag + "_remainder"))
                direction = .5 * (alone-raw + total-rest)
                residual = .5 * (rest-raw + total-alone)
                if not np.allclose(direction + residual, total-raw):
                    raise ValueError("Invalid contribution decomposition")
                records.append(dict(suite=suite, band=band, metric=metric, projection=tag, tables=len(part),
                                    actual=(total-raw).mean(), explained=direction.mean(), remaining=residual.mean(),
                                    direction_only=(alone-raw).mean(), complement_only=(rest-raw).mean(),
                                    remaining_after_projection=(total-alone).mean(),
                                    energy_mean=part[tag + "_fraction"].mean(),
                                    energy_median=part[tag + "_fraction"].median(),
                                    fitted_weight_median=part.weight_fit.median(),
                                    **counts(total-alone)))
    return pd.DataFrame(records)


def main() -> None:
    """Summarize independently replayed probabilities on all splits, then restrict to unseen inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results" / "value")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=ROOT / "results" / "value" / "report")
    args = parser.parse_args()
    published = pd.read_csv(args.report / "draws.csv", dtype={"split": str})
    data, scope = [read(args.root, a) for a in (False, True)]
    validate(data, published)
    validate(scope, published)
    if data.loc[data.c <= 10, ["weight_fraction", "span_fraction"]].isna().any().any():
        raise ValueError("Missing decomposition")
    keys = [*KEYS, "idx", "trial", "features", "d", "novel", *["raw_" + k for k in METRICS],
            *["novel_raw_" + k for k in METRICS]]
    keys = [k for k in keys if k in data]
    for k in keys:
        if not data[k].equals(scope[k]):
            raise ValueError(("Mismatch under the read-volume ablation", k))
    data = pd.concat((data, scope.drop(columns=keys)), axis=1)
    data["repeat_rate"] = 1-data.novel/data.q
    for key in ("changed", "fixed", "broken"):
        data[key + "_pct"] = 100 * data[key] / data.q
    by_table = summarize(data)
    arms = ["full", "raw", "prior", "write", "late", "proposed", *[k + "_proposed" for k in SCOPES]]
    result = subset(by_table, arms)
    decomposition = attribution(by_table)
    args.out.mkdir(exist_ok=False)
    for key, frame in (("draws", data), ("tables", by_table), ("novel", result), ("geometry", decomposition)):
        frame.to_csv(args.out / f"{key}.csv", index=False)
    print(by_table.groupby("suite")[["repeat_rate", "changed_pct", "fixed_pct", "broken_pct"]].mean())
    print(decomposition.to_string(index=False))


if __name__ == "__main__":
    main()
