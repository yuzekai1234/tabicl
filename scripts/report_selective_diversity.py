"""Explain the marginal log-loss gain from a write before and after blending.

    python scripts/report_selective_diversity.py --trace a220_trace --out diversity_279_dev
    python scripts/report_selective_diversity.py --trace a244_trace --out diversity_279

The shifted endpoints are available for the main condition with extra
columns. At exact, unclipped probabilities Jensen gaps depend on predictions
only. Recorded metric contrasts include float32 softmax, normalization and
a 1e-15 probability floor. Keep every measured residual and inspect sign.
AUC is supplied only for the actual before and after interventions.
"""

from __future__ import annotations

import argparse
import re

import numpy as np
import pandas as pd

import study_selective_native as native
from report_selective_components import IDS, UNITS


ARMS = ("columns", "both", "columnsfix", "shift", "late", "dual", "shallow",
        "subset", "count", "only", "fullblend")
ALPHA = .75


# ---- A common baseline can be subtracted from all loss observations
def _breakdown(x: pd.DataFrame) -> pd.DataFrame:
    if not set(ARMS).issubset(x.columns) or not np.isfinite(x[list(ARMS)]).all().all():
        raise ValueError("Missing comparable predictions")
    out = pd.DataFrame(index=x.index)
    for name, deep, mixed in (
        ("bare", x["count"], x["only"]), ("off", x.columnsfix, x.late),
        ("on", x["shift"], x.dual), ("dense", 0., x.fullblend),
    ):
        out["gap_" + name] = ALPHA * deep + (1. - ALPHA) * x.shallow - mixed
    out["raw"] = x.both - x["columns"]
    out["adjusted"] = x["shift"] - x.columnsfix
    out["blended"] = x.dual - x.late
    out["prior"] = out.adjusted - out.raw
    out["damping"] = -(1. - ALPHA) * out.adjusted
    out["lost_diversity"] = out.gap_off - out.gap_on
    out["interaction"] = out.blended - out.raw
    np.testing.assert_allclose(out.prior + out.damping + out.lost_diversity, out.interaction, atol=1.e-11)
    return out


def _pair(pairs: pd.DataFrame) -> pd.DataFrame:
    g = pairs[pairs.reference.eq("dense") & pairs.point.isin(ARMS)].copy()
    g["band"] = np.where(g.n >= 16384, "long", "medium")
    if (not len(g) or g.duplicated([*IDS, "point"]).any() or g.groupby(IDS).size().ne(len(ARMS)).any()
            or g.groupby(IDS[:-1]).active_sha.nunique().ne(1).any() or g.active_sha.isna().any()):
        raise ValueError("Labels, K or experiment grid changed")
    grid = g.set_index([*IDS, "point"])[["d_logloss", "d_auc"]].unstack("point")
    result = _breakdown(grid.d_logloss)
    z = grid.d_auc
    result["auc_raw"] = z.both - z["columns"]
    result["auc_adjusted"] = z["shift"] - z.columnsfix
    result["auc_blended"] = z.dual - z.late
    result["auc_interaction"] = result.auc_blended - result.auc_raw
    result["gap_min"] = result[["gap_" + tag for tag in ("bare", "off", "on", "dense")]].min(axis=1)
    return result.reset_index()


# ---- Resample paired tables or distinct sources
def _summary(data: pd.DataFrame, samples: int = 20000) -> tuple[pd.DataFrame, pd.DataFrame]:
    fields = [x for x in data if x not in IDS and x != "gap_min"]
    fold = data.groupby(UNITS + ["split"], as_index=False)[fields].mean()
    rows = fold.groupby(UNITS, as_index=False)[fields].mean()
    summaries = []
    for (profile, band), block in rows.groupby(["profile", "band"]):
        sections = list(block.groupby("suite"))
        if {"tabarena", "talent"}.issubset(set(block.suite)):
            sub = block[block.strict_source].groupby("family", as_index=False)[fields].mean()
            if len(sub):
                sections.append(("strict_source", sub))
        for suite, frame in sections:
            idx = np.random.default_rng(1789).integers(len(frame), size=(samples, len(frame)))
            for name in fields:
                values = frame[name].to_numpy()
                lo, hi = np.quantile(values[idx].mean(1), [.025, .975])
                summaries.append(dict(profile=profile, band=band, scope=suite, units=len(frame),
                                      term=name, mean=values.mean(), median=np.median(values), lo=lo, hi=hi,
                                      positive=int((values > 0.).sum()), negative=int((values < 0.).sum())))
    return pd.DataFrame(summaries), rows


def main() -> None:
    """Validate paired effects and inspect any numerical violations of Jensen's bound."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True)
    cfg = p.parse_args()
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in vars(cfg).values()):
        p.error("Use simple record labels")
    raw, meta = native._read(cfg.trace)
    pairs = _pair(native._paired(raw, meta["args"]))
    summary, tables = _summary(pairs)
    dst = native.RUNS / cfg.out
    dst.mkdir(exist_ok=False)
    for label, frame in (("summary", summary), ("tables", tables), ("pairs", pairs)):
        frame.to_csv(dst / f"{label}.csv", index=False, mode="x")
    print("Checked", len(pairs), "paired draws", "minimum gap", pairs.gap_min.min(),
          "negative draws", int(pairs.gap_min.lt(0).sum()))


if __name__ == "__main__":
    main()
