"""Compare averaging metrics from equal-half matched and crossed sources.

    python scripts/report_selective_crossed_memory.py --trace a275_dev --out crossover_275_dev

No ensembling predictions. The pairing shares K and the neural features.
Each replicate is first symmetrized by swapping the roles of the U halves.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

import study_selective_native as native
import study_selective_crossed_memory as lab


# ---- Paired half-sample effects
GROUPS = ["suite", "dataset", "family", "strict_source", "band", "profile"]
KEYS = [*GROUPS, "split", "trial", "active_sha", "row_key"]
SCORES = ("auc", "logloss", "brier")


def _effects(grid: pd.DataFrame) -> dict[str, pd.Series]:
    same = .5 * (grid.aa + grid.bb)
    apart = .5 * (grid.ab + grid.ba)
    late = .5 * (grid.latea + grid.lateb)
    write = .5 * (grid.writea + grid.writeb)
    return {
        "cross_minus_same": apart - same,
        "matching_write": same - late,
        "disjoint_write": apart - late,
        "unblended_write": write - grid.prioronly,
        "full_write": grid.baredual - grid["only"],
        "change_output": .5 * (grid.af + grid.bf) - same,
        "change_input": .5 * (grid.fa + grid.fb) - same,
        "change_both": grid.baredual - same,
        "cross_minus_full": apart - grid.baredual,
        "full_interaction": grid.baredual - grid["only"] - grid.fullwrite + grid.prioronly,
    }


def _pairs(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw[raw.strategy.ne("dense")].copy()
    frame["tag"] = frame.strategy.str.removeprefix("sample_")
    frame["band"] = np.where(frame.n.ge(16384), "long", "medium")
    info = pd.json_normalize(frame.diagnostics.map(json.loads))
    if (not len(frame) or set(frame.tag) != set(lab.RULES) or frame.duplicated(KEYS + ["tag"]).any()
            or frame.groupby(KEYS).size().ne(len(lab.RULES)).any()
            or not np.isfinite(frame[list(SCORES)]).all().all()
            or (info.half * 2 != info.omitted // 2 * 2).any()):
        raise ValueError("Expected the same complete grid for each K and equal-sized U parts")
    frame["response"] = info.response.to_numpy()
    frame["shared_score"] = info.shared_score.to_numpy()
    alignment = frame.groupby(KEYS)[["response", "shared_score"]].mean()
    entries = {}
    for label in SCORES:
        values = frame.set_index([*KEYS, "tag"])[label].unstack("tag")
        for effect, result in _effects(values).items():
            entries.setdefault(effect, {})["d_" + label] = (100. if label == "auc" else 1.) * result
    return pd.concat([pd.DataFrame(data).join(alignment).reset_index().assign(effect=effect)
                      for effect, data in entries.items()], ignore_index=True)


def _summary(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    group = GROUPS + ["effect"]
    cols = ["d_" + k for k in SCORES] + ["response", "shared_score"]
    fold = pairs.groupby(group + ["split"], as_index=False)[cols].mean()
    table = fold.groupby(group, as_index=False)[cols].mean()
    out = []
    for key, block in table.groupby(["band", "profile", "effect"]):
        scopes = list(block.groupby("suite"))
        if {"tabarena", "talent"}.issubset(set(block.suite)):
            fam = block[block.strict_source].groupby("family", as_index=False)[cols].mean()
            if len(fam):
                scopes.append(("strict_source", fam))
        for name, units in scopes:
            row = dict(zip(["band", "profile", "effect"], key))
            row.update(scope=name, units=len(units), wins=int((units.d_auc > 0).sum()),
                       worst=units.d_auc.min(), median=units.d_auc.median())
            idx = np.random.default_rng(1789).integers(len(units), size=(20000, len(units)))
            for col in cols:
                x = units[col].to_numpy()
                row[col] = x.mean()
                row[col + "_lo"], row[col + "_hi"] = np.quantile(x[idx].mean(1), [.025, .975])
            out.append(row)
    return pd.DataFrame(out), table


def main() -> None:
    """Read checksummed worker metadata and export symmetrized comparisons."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not all(re.fullmatch("[A-Za-z0-9_-]+", v) for v in vars(args).values()):
        p.error("Invalid label")
    raw, _ = native._read(args.trace)
    pairs = _pairs(raw)
    summary, table = _summary(pairs)
    dest = native.RUNS / args.out
    dest.mkdir(exist_ok=False)
    for label, frame in (("summary", summary), ("tables", table), ("pairs", pairs)):
        frame.to_csv(dest / f"{label}.csv", mode="x", index=False)
    print("Verified", len(pairs), "symmetrized contrasts")


if __name__ == "__main__":
    main()
