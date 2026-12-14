"""Lock a separate global shallow weight for each column treatment on training data.

    python scripts/report_rars_column_grid.py --out uj_grid

Use exactly three training-only panels. No TabArena score enters the coefficient
selection because its train folds overlap other evaluation folds.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from _rars_column_mix import GRID, INPUTS, METHODS, MODES, select
from _rars_reg_data import file_hash
from report_rars_cascade import SPLIT, SRC, TRIAL, _classroom
from report_rars_signal_trials import META
from study_rars_reg_bank import ROOT


# ---- Match all archived outcomes of the unchanged primary input
def _frame(tag: str) -> pd.DataFrame:
    result = []
    for i in range(3):
        base = _classroom("fca"+str(i+1))
        trial = _classroom(tag+str(i+1))
        for idx, row in trial.items():
            old = base[idx]
            if (any(row[k] != old[k] for k in META)
                    or (row["trial"], row["holdout"]) != (TRIAL[i], SPLIT[i])
                    or row["k"] != (row["n"]+3)//4):
                raise ValueError(("Different trial", i, idx))
            score = row["scores"]
            for arm, label in (("plain", "off"), ("injected", "old")):
                for w, source in ((0, "only"), (60, "60")):
                    if score[f"{SRC}/{w}/native_{arm}"] != old["scores"][f"{SRC}/{source}/{label}"]:
                        raise ValueError(("Different baseline", idx, i, w, arm))
            for method in METHODS:
                if score[f"{SRC}/100/{method}"] != score[f"{SRC}/100/native_plain"]:
                    raise ValueError(("Different direct evidence", idx, i, method))
                for w in GRID:
                    acc, nll, auc = score[f"{SRC}/{w}/{method}"]
                    result.append(dict(idx=idx, repeat=i+1, suite=row["suite"], name=row["dataset"], n=row["n"],
                                       c=row["c"], k=row["k"], method=method, weight=w, acc=100.*acc,
                                       logloss=nll, auc=auc))
    draws = pd.DataFrame(result)
    if draws.duplicated(["suite", "name", "repeat", "method", "weight"]).any():
        raise ValueError("Duplicate score")
    if len(draws) != 238*3*len(METHODS)*len(GRID):
        raise ValueError("Missing score")
    return draws


def choose(tables: pd.DataFrame) -> dict[str, int]:
    """Use only the held-out portion of the fixed-split training tables."""
    study = tables[tables.suite.eq("talent")]
    if (set(study.method) != set(METHODS) or set(study.weight) != set(GRID) or study.name.nunique() != 200
            or study.duplicated(["name", "method", "weight"]).any()
            or len(study) != 200*len(METHODS)*len(GRID) or not np.isfinite(study.logloss).all()):
        raise ValueError("Unbalanced calibration set")
    grouped = study.groupby(["method", "weight"], sort=True).logloss.mean()
    return {arm: int(select(grouped.loc[arm].to_dict())) for arm in METHODS}


def _scores(part: pd.DataFrame) -> dict[str, float]:
    ta, tl = part[part.suite == "tabarena"], part[part.suite == "talent"]
    if len(ta) != 38 or len(tl) != 200 or ta[ta.c.eq(2)].auc.isna().any():
        raise ValueError("Unbalanced summary")
    return dict(ta_acc=ta.acc.mean(), ta_auc=ta.loc[ta.c == 2, "auc"].mean(),
                ta_logloss=ta.loc[ta.c > 2, "logloss"].mean(), tl_acc=tl.acc.mean(), tl_logloss=tl.logloss.mean())


def main() -> None:
    """Record the complete grid, paired controls and the global coefficient manifest."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="qgrid")
    args = p.parse_args()
    if not args.out.isidentifier() or not args.tag.isidentifier():
        raise ValueError("Invalid tag")
    draws = _frame(args.tag)
    keys = ["suite", "name", "idx", "method", "weight"]
    tables = draws.drop(columns="repeat").groupby(keys, as_index=False).mean(numeric_only=True)
    weights = choose(tables)
    print("selected", weights)
    scores = []
    for (arm, w), part in tables.groupby(["method", "weight"]):
        scores.append(dict(method=arm, weight=w, **_scores(part)))
    grid = pd.DataFrame(scores)
    configs = []
    for name in INPUTS:
        for mode in MODES:
            method = name+"_"+mode
            for scheme, w in (("own", weights[method]), ("locked", 60), ("paired", weights[name+"_plain"])):
                rec, = grid[(grid.method == method) & (grid.weight == w)].to_dict("records")
                configs.append(dict(scheme=scheme, **rec))
    folder = ROOT / args.out
    folder.mkdir(exist_ok=False)
    for name, frame in (("draws", draws), ("tables", tables), ("grid", grid), ("choices", pd.DataFrame(configs))):
        frame.to_csv(folder / f"{name}.csv", index=False, float_format="%.17g", lineterminator="\n")
    manifest = dict(suite="talent", tables=200, folds=SPLIT[:3], trials=TRIAL[:3], weights=weights,
                    primary="mean_training_validation_logloss", step=5,
                    files={f.name: file_hash(f) for f in sorted(folder.glob("*.csv"))})
    (folder / "weights.json").write_text(json.dumps(manifest, sort_keys=True, indent=2)+"\n")
    print("verified", len(draws), len(tables), file_hash(folder / "weights.json"))


if __name__ == "__main__":
    main()
