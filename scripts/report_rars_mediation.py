"""Combine six internal splits before table-level resampling of pathway interventions.

    python scripts/report_rars_mediation.py --source ujroutes --out ujroutes_all

A read-only aggregation of report_rars_routes.py. The two halves must use the
same joint treatment. Outcomes never determine which split or dataset is kept.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from report_rars_routes import KEYS, _corr, _groups, _main_group, report
from study_rars_reg_bank import ROOT


# ---- Compare paired pathway effects beyond the equality of their population means
def merge_groups(src: Path) -> pd.DataFrame:
    """Check the holdout and sampling plan before averaging."""
    draws = pd.read_csv(src / "draws.csv")
    trials = [17, 71, 209, 337, 519, 811]
    holdout = [541, 1699, 4111, 2731, 3517, 4921]
    if set(draws.family) != {"regression", "uroute", "urouteb"}:
        raise ValueError("Unexpected treatment families")
    for j, (t, split) in enumerate(zip(trials, holdout, strict=True)):
        treatment = "uroute" if j < 3 else "urouteb"
        idx = (draws.family == treatment) & (draws.repeat == j%3+1)
        group = draws[idx]
        if not (group.trial == t).all() or not (group.holdout == split).all():
            raise ValueError("Changed internal split")
        if len(group[(group["mode"] == "60") & (group.metric == "acc")]) != 238:
            raise ValueError("Incomplete coverage")
        draws.loc[idx, "repeat"] = j+1
    draws.loc[draws.family.isin(("uroute", "urouteb")), "family"] = "unified"
    counts = draws.groupby(KEYS + ["dataset"]).size()
    if (counts.loc["unified"] != 6).any() or (counts.loc["regression"] != 3).any():
        raise ValueError("Changed group sizes")
    if draws.duplicated(KEYS + ["dataset", "repeat"]).any():
        raise ValueError("Duplicated draw")
    return draws


def diagnostics(tables: pd.DataFrame) -> pd.DataFrame:
    """Assess support of localization claims with cross-table agreement and failures."""
    effects = ["take_a", "block_a", "a", "r", "v"]
    records = []
    for key, group in tables.groupby(KEYS):
        for label, subset in _groups(group):
            info = dict(zip(KEYS, key), band=label)
            if not _main_group(info):
                continue
            x = subset.on.to_numpy()
            y = subset.query_target.to_numpy()
            nonzero, negative = np.abs(x) > 1.e-10, x < -1.e-10
            worst, best = x.argmin(), x.argmax()
            for effect in effects:
                z = subset[effect].to_numpy()
                match = ((x > 1.e-10) & (z > 1.e-10)) | (negative & (z < -1.e-10))
                wrong = (z < -1.e-10) & (x > 1.e-10) | (z > 1.e-10) & negative
                records.append(dict(**info, path=effect, tables=len(subset), nonzero=nonzero.sum(),
                                    positive=(x > 1.e-10).sum(), negative=negative.sum(),
                                    negative_but_aligned=(negative & (y > 0.)).sum(),
                                    on=x.mean(), path_mean=z.mean(), aligned=np.median(y),
                                    match=match.sum(), opposite=wrong.sum(), spearman=_corr(x, z),
                                    mae=np.abs(x-z).mean(), median_abs_diff=np.median(np.abs(x-z)),
                                    worst=subset.dataset.iloc[worst], worst_effect=x[worst], worst_path=z[worst],
                                    best=subset.dataset.iloc[best], best_effect=x[best], best_path=z[best]))
    return pd.DataFrame(records)


def main() -> None:
    """Write a joint route bundle in a fresh directory."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not args.source.isidentifier() or not args.out.isidentifier():
        raise ValueError("Unexpected directory")
    data = merge_groups(ROOT / args.source)
    out = ROOT / args.out
    out.mkdir(exist_ok=False)
    report(data, out)
    result = diagnostics(pd.read_csv(out / "tables.csv"))
    result.to_csv(out / "agreement.csv", index=False)
    print("complete", len(data), len(result), flush=True)


if __name__ == "__main__":
    main()
