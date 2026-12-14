"""Match selective models to single contexts by observed latency, never by scores.

A800, after a complete scale run with --timed:
    python scripts/match_selective_scale.py --out matched_73 \
        --runs a73_match_short a73_match_short32 a73_match_native

A request can have no affordable control or no measurement within the target
range. Keep these failures and only average tables with every seed and fold
matched. Report both coverage and the available measurements.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd

from summarize_selective_scale import KEYS, RESULTS, _read
from summarize_selective_time import _nearest, _under


# ---- Per split and seed, compare the same examples
def _control_set(frame: pd.DataFrame, encoder: str, kind: str, prefix: str = "") -> pd.DataFrame:
    """Require the identical column precision policy for the truncated control."""
    full = prefix or "dense"
    return frame[frame.method.isin((f"t1_{prefix}{kind}_{encoder}", f"t1_{full}_{encoder}"))].sort_values("point")


def _match(frame: pd.DataFrame) -> pd.DataFrame:
    if not {"cold_ms", "repeat_ms"}.issubset(frame):
        raise ValueError("Use actual timings")
    pairs = []
    for keys, table in frame.groupby(KEYS, sort=True):
        partition = (table.contexts > 1) & table.method.str.startswith("t")
        primary = table[(table.actual_views == 1) & (partition | table.method.str.startswith("a1_"))]
        if primary.empty or table.point.duplicated().any():
            raise ValueError("Missing selective model or repeated policy")
        for _, row in primary.iterrows():
            encoder = row.method.rsplit("_", 1)[-1]
            prefix = next((p for p in ("codes", "device") if f"_{p}" in row.method), "")
            for kind in ("sample", "impact"):
                controls = _control_set(table, encoder, kind, prefix)
                if not (controls.k > 0).any():
                    continue
                for metric in ("cold_ms", "repeat_ms"):
                    budget = row[metric]
                    # Ceilings are applied to measured medians. Same rows
                    # can differ by up to G-1 due to rounding in the partition.
                    same_size = controls[(row.support_slots - controls.support_slots).between(0, row.contexts - 1)]
                    estimators = (
                        ("within_10pct", _nearest(controls, metric, budget)),
                        ("affordable", _under(controls, metric, budget, ["support_slots"])),
                        ("same_slots", _under(same_size, metric, np.inf, ["support_slots"])),
                    )
                    for rule, ref in estimators:
                        pair = dict(zip(KEYS, keys))
                        pair.update(candidate=row.point, control=kind, metric=metric, rule=rule, matched=ref is not None,
                                    n=row.n, q=row.q, slots=row.slots, candidate_ms=budget)
                        if ref is not None:
                            pair.update(
                                reference=ref.point, reference_ms=ref[metric], reference_slots=ref.slots,
                                log_speed=np.log(ref[metric] / budget), d_auc=(row.auc - ref.auc) * 100,
                                d_acc=(row.acc - ref.acc) * 100, d_logloss=row.logloss - ref.logloss,
                                d_tail_logloss=row.tail_logloss - ref.tail_logloss,
                            )
                        pairs.append(pair)
    if not pairs:
        raise ValueError("No common precision settings with a single truncated context")
    return pd.DataFrame(pairs)


# ---- Aggregate equal-weight tables and retain coverage
GROUP = ["suite", "precision", "candidate", "control", "metric", "rule"]


def _summarize(pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records, summary = [], []
    for cfg, group in pairs.groupby(GROUP):
        metadata = dict(zip(GROUP, cfg))
        fields = ["n", "q", "slots", "candidate_ms", "reference_ms", "reference_slots",
                  "log_speed", "d_auc", "d_acc", "d_logloss", "d_tail_logloss"]
        complete = []
        for name, table in group.groupby("dataset"):
            record = dict(**metadata, dataset=name, total=len(table), hits=int(table.matched.sum()))
            if table.matched.all():
                means = table.groupby("split")[fields].mean().mean()
                complete.append(means)
                record.update(**means.to_dict(), speed=np.exp(means.log_speed))
            records.append(record)
        item = dict(**metadata, matched=len(complete), datasets=group.dataset.nunique(), hits=int(group.matched.sum()),
                    total=len(group))
        if complete:
            block = pd.DataFrame(complete)
            rng = np.random.default_rng(75491)
            idx = rng.integers(len(block), size=(20000, len(block)))
            item.update(**block.mean().to_dict(), speed=np.exp(block.log_speed.mean()), worst=block.d_auc.min(),
                        wins=int((block.d_auc > 0).sum()))
            for col in ("d_auc", "d_logloss", "log_speed"):
                draws = block[col].to_numpy()[idx].mean(1)
                lo, hi = np.quantile(draws, [.025, .975])
                if col == "log_speed":
                    col, lo, hi = "speed", np.exp(lo), np.exp(hi)
                item[col + "_lo"], item[col + "_hi"] = lo, hi
        summary.append(item)
    return pd.DataFrame(records), pd.DataFrame(summary)


def main() -> None:
    """Read validated grids, never pool different workloads or checkpoints."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if (len(set(args.runs)) != len(args.runs)
            or not all(re.fullmatch("[a-zA-Z0-9_-]+", k) for k in [*args.runs, args.out])):
        p.error("Use distinct run names and a fresh output directory")
    files, metadata = [], {}
    for name in args.runs:
        frame, metadata[name] = _read(name)
        pairs = _match(frame)
        tables, summary = _summarize(pairs)
        resident = metadata[name]["args"].get("preloaded", False)
        files.append([df.assign(run=name, preloaded=resident) for df in (pairs, tables, summary)])
    dst = RESULTS / args.out
    dst.mkdir(exist_ok=False)
    for tag, frames in zip(("pairs", "tables", "summary"), zip(*files)):
        out = pd.concat(frames, ignore_index=True)
        out.to_csv(dst / f"{tag}.csv", index=False, mode="x")
        print(tag, len(out), dst)
    (dst / "config.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
