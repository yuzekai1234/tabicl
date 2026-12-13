"""Measure association of support-side signal with the *increment* from writing.

    python scripts/report_selective_dose.py --signal a259_dev --walk a267_dev --gate a270_dev --out dose_274_dev
    python scripts/report_selective_dose.py --signal a259_signal --walk a267_walk --gate a270_gate --out dose_274

Exploratory, after the first transfer. All contrasts keep the same posterior
and output mixture. Check overlapping predictive controls before combining
diagnostics. Associate support-only indicators with per-task changes, without
choosing a deployment threshold from test performance.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

import study_selective_native as native


# ---- Require the same supports, labels, estimator and neural settings for all three studies
KEYS = ["suite", "dataset", "family", "strict_source", "row_key", "split", "profile", "trial", "active_sha", "n", "q"]
EXPERIMENTS = {
    "signal": ("dual", "resolution", "variance", "absolute", "combined"),
    "walk": ("walk", "root", "polar", "diffuse"),
    "gate": ("conditional", "marginal", "coefficient"),
}
COMMON = ("dual", "resolution", "off")
DOSES = ["support_dose", "query_dose"]
INDICATORS = ["query_variation", "support_variation", "marginal", "conditional", "coefficient", "linear", "reliability"]


def _load(name: str) -> tuple[pd.DataFrame, dict]:
    raw, meta = native._read(name)
    if meta["args"]["encoder"] != "first" or meta["args"]["reader"] != "paired":
        raise ValueError("Unexpected estimators")
    diag = pd.json_normalize(raw.diagnostics.map(json.loads))
    raw = pd.concat([raw.reset_index(drop=True), diag.reset_index(drop=True)], axis=1)
    original = raw.strategy.str.removeprefix("sample_")
    data = raw.loc[raw.profile.eq("1/4") & raw.trial.isin([17, 71, 209])].copy()
    data["tag"] = original.loc[data.index]
    return data, meta


def _extract(df: pd.DataFrame, base: str, tag: str) -> pd.DataFrame:
    name = ("late" if base == "columns" else "only") if tag == "off" else (
        tag if base == "columns" else "bare" + tag
    )
    frame = df.loc[df.tag.eq(name)].set_index(KEYS).sort_index()
    if not len(frame) or not frame.index.is_unique:
        raise ValueError("Incomplete score or nonunique key")
    return frame


def _combine(inputs: dict[str, pd.DataFrame], base: str) -> pd.DataFrame:
    reference = inputs["signal"]
    controls = {tag: _extract(reference, base, tag) for tag in COMMON}
    baseline = controls["off"]
    scores = ["auc", "logloss"]
    for values in inputs.values():
        for tag in COMMON:
            a = _extract(values, base, tag)
            b = controls[tag]
            if not a.index.equals(baseline.index) or not np.allclose(a[scores], b[scores], atol=1.e-5, rtol=0.):
                raise ValueError("Different assignments or shared control")
    extra = _extract(inputs["gate"], base, "resolution")
    stat = extra[INDICATORS].copy()
    stat["probability_gain"] = np.sqrt(stat.query_variation)
    out = []
    for key, modes in EXPERIMENTS.items():
        for method in modes:
            source = _extract(inputs[key], base, method)
            if not source.index.equals(baseline.index):
                raise ValueError("Missing paired write")
            part = stat.join(source[DOSES], validate="one_to_one")
            part["effect"] = 100. * (source.auc - baseline.auc)
            part["loss"] = source.logloss - baseline.logloss
            part["d_vs_dual"] = 100. * (source.auc - controls["dual"].auc)
            part["ll_vs_dual"] = source.logloss - controls["dual"].logloss
            part["harm"] = (part.effect < -.2).astype(float)
            if not np.isfinite(part).all().all() or part[DOSES].lt(0).any().any():
                raise ValueError("Invalid diagnostic value")
            out.append(part.reset_index().assign(encoder=base, method=method))
    frame = pd.concat(out, ignore_index=True)
    # In this scalar control the query gain was computed from K alone.
    doses = frame.pivot(index=KEYS, columns="method", values="query_dose")
    np.testing.assert_allclose(doses.resolution, doses.dual * stat.probability_gain, rtol=1.e-4, atol=3.e-6)
    return frame.assign(band=np.where(frame.n.ge(16384), "long", "medium"))


def _spearman(a: pd.Series, b: pd.Series) -> float:
    # Means of one versus three folds may differ by an ulp even for
    # identical constants. Do not assign spurious ranks to those ties.
    a, b = a.round(12), b.round(12)
    if min(a.nunique(), b.nunique()) <= 1:
        return np.nan
    return float(a.rank().corr(b.rank()))


def _summarize(all_pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = ["band", "encoder", "method"]
    group = ["suite", "dataset", "strict_source", "family", *labels]
    cols = [*INDICATORS, "probability_gain", *DOSES, "effect", "loss", "d_vs_dual", "ll_vs_dual", "harm"]
    folds = all_pairs.groupby(group + ["split"], as_index=False)[cols].mean()
    tables = folds.groupby(group, as_index=False)[cols].mean()
    output = []
    for key, part in tables.groupby(labels):
        groups = list(part.groupby("suite"))
        if {"tabarena", "talent"}.issubset(set(part.suite)):
            groups.append(("strict_source", part[part.strict_source].groupby("family", as_index=False)[cols].mean()))
        for scope, data in groups:
            if not len(data):
                continue
            summary = dict(zip(labels, key))
            summary.update(scope=scope, units=len(data), wins=int((data.effect > 0).sum()), worst=float(data.effect.min()))
            summary.update(data[cols].mean().to_dict())
            summary.update({"rank_" + k: _spearman(data[k], data.effect) for k in [*INDICATORS, *DOSES]})
            output.append(summary)
    return pd.DataFrame(output), tables


def main() -> None:
    """Combine matching original, bounded and support-audit controls."""
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("signal", "walk", "gate", "out"):
        p.add_argument("--" + key, required=True)
    args = p.parse_args()
    if not all(re.fullmatch("[A-Za-z0-9_-]+", v) for v in vars(args).values()):
        p.error("Unexpected name")
    data = {k: _load(getattr(args, k))[0] for k in EXPERIMENTS}
    pairs = pd.concat([_combine(data, group) for group in ("columns", "plain")], ignore_index=True)
    summary, tables = _summarize(pairs)
    root = native.RUNS / args.out
    root.mkdir(exist_ok=False)
    for label, df in (("pairs", pairs), ("tables", tables), ("summary", summary)):
        df.to_csv(root / f"{label}.csv", mode="x", index=False)
    print("Checked", len(pairs), "same-output increments")


if __name__ == "__main__":
    main()
