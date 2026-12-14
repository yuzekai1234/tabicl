"""Summarize the fixed, paired RARS path and read-swap diagnostics on the server.

    python scripts/report_rars_interventions.py --out results/value/interventions/report
    python scripts/report_rars_interventions.py --audit-only

No rankings across metrics with different units, and no alternative main model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import report_rars_value as analysis
from _rars_value_ledger import KEYS, METRICS, SCOPES, SEEDS, _values

COMPONENTS = ("late", "proposed", "common", "factor", "support", "query", "norm_common", "norm_factor",
              "row_common", "noise", "swap_factor", "swap_label")
SCANS = tuple(w + "_" + o for o in SCOPES for w in ("off", *SCOPES))
KEY = [*KEYS, "idx", "features", "trial", "seed", "k", "folds", "assigned", "raw_hash", "code", "original_ids"]
PAIRS = [("late", arm) for arm in COMPONENTS[1:]] + [(arm, "proposed") for arm in COMPONENTS[2:]]
PAIRS += [(a+"_"+o, b+"_"+o) for o in SCOPES for a, b in analysis.INCREMENTS]
PAIRS += [(w+"_"+a, w+"_"+b) for w in ("off", *SCOPES) for a, b in analysis.INCREMENTS]
PAIRS += [("off_"+o, w+"_"+o) for w in SCOPES for o in SCOPES]
PAIRS += [(a+"_"+a, b+"_"+b) for a, b in analysis.INCREMENTS]
ROOT = analysis.ROOT / "results" / "value"


# ---- Exact matching across the two replay files and the locked run
def collect(root: Path, arm: str, partial: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Require a distinct, complete replay for every trial."""
    draws, matched, audit = [], [], []
    for i in range(1340):
        parent = "main" if arm == "components" else "access"
        coded = json.loads((root / "original" / f"{i}.json").read_text())["c"] > 10
        path = root / "fixed" / parent / f"{i}.json" if coded else root / "interventions" / arm / f"{i}.json"
        if not path.exists() and partial:
            continue
        obj = json.loads(path.read_text())
        meta = obj["meta"]
        if i != meta["idx"] or tuple(t["trial"] for t in obj["rows"]) != SEEDS:
            raise ValueError("Wrong replay index")
        for draw in obj["rows"]:
            record = {**meta, **draw}
            keys = {k: record[k] for k in KEY}
            if coded:
                if draw["matched"] != (4 if arm == "components" else 6):
                    raise ValueError("Missing coded repetition")
                for tag, comp in draw["difference"].items():
                    audit.append(dict(**keys, parent=parent, arm=tag, **draw["drift"].get(tag, {}),
                                      **{f"stable_{k}": v for k, v in draw["official"][tag].items()},
                                      **{f"diff_{k}": v for k, v in comp.items()}))
            vals = _values(draw["metrics"], COMPONENTS if arm == "components" else SCANS)
            draws.append(dict(**keys, **vals))
            for head, item in draw["checks"].items():
                for name in ("common", "factor"):
                    norms = item[name + "_scales"]
                    matched.append(dict(**keys, head=head, direction=name, empty_row=item["empty_row"],
                                        swapped=item["swapped"], measured=len(norms),
                                        max_error=max([abs(r - 1) for r in norms] + [0.])))
    return pd.DataFrame(draws), pd.DataFrame(matched), pd.DataFrame(audit)


def join(root: Path, base: Path, partial: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Columns for the main baseline and the three diagonal probes must agree before aggregation."""
    domain, scale, one = collect(root, "components", partial)
    grid, _, two = collect(root, "cross", partial)
    audit = pd.concat([one, two], ignore_index=True)
    print("Checked", len(domain), len(grid))
    if partial and (domain.empty or grid.empty):
        return pd.DataFrame(), scale, audit
    both = domain.merge(grid, on=KEY, validate="1:1")
    if partial:
        return both, scale, audit
    primary = pd.read_csv(base / "draws.csv", dtype={"split": str}).set_index(KEY).sort_index()
    combined = both.set_index(KEY).sort_index()
    if len(combined) != 4020 or not primary.index.equals(combined.index):
        raise ValueError("Different paired conditions")
    check = {k: k for k in ("late", "proposed", "common", "factor")}
    check.update({t+"_"+t: t+"_proposed" for t in SCOPES})
    check.update({"off_"+t: t+"_late" for t in SCOPES})
    for key, tag in check.items():
        parent = "access" if tag.startswith("p") and tag[1].isdigit() else "main"
        adjust = audit[(audit.parent == parent) & (audit.arm == tag)].set_index(KEY)
        if len(adjust) != 36 or not adjust.index.is_unique:
            raise ValueError(("Incomplete fixed-order rerun", tag))
        for metric in METRICS:
            observed = combined[key+"_"+metric]
            source = primary[tag+"_"+metric]
            if not np.allclose(observed.loc[adjust.index], adjust["stable_"+metric], rtol=0., atol=1.e-14):
                raise ValueError(("Different fixed replay", key, tag))
            diff = adjust["diff_"+metric].reindex(source.index, fill_value=0.)
            if not np.allclose(observed - source, diff, rtol=0., atol=1.e-14):
                raise ValueError(("Difference from original not accounted for", key, tag))
    for col in ["full_acc", "v2_acc", "proposed_flops", "full_flops"]:
        combined[col] = primary[col]
    return combined.reset_index(), scale, audit


# ---- Paired effects under both paths, not a decomposition of model internals
def effects(v: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Two-player marginal contributions averaged over both orders."""
    off, q, a, joint = (v[k] for k in ("late", "query", "support", "proposed"))
    lo, hi = v["p25_p25"], v["p100_p100"]
    early, last = v["p100_p25"], v["p25_p100"]
    result = dict(
        write=joint - off,
        support_given_query=joint - q,
        query_given_support=joint - a,
        support_query_interaction=joint - q - a + off,
        support_share=.5 * (a - off + joint - q),
        query_share=.5 * (q - off + joint - a),
        read=hi - lo,
        write_side=.5 * (early - lo + hi - last),
        output_side=.5 * (last - lo + hi - early),
        write_output_interaction=hi - last - early + lo,
        read_write_given_full_output=hi - last,
        read_output_given_full_write=hi - early,
        write_advantage_at_100_minus_25=(hi - v["off_p100"]) - (lo - v["off_p25"]),
    )
    if not (np.allclose(result["support_share"] + result["query_share"], joint - off) and
            np.allclose(result["write_side"] + result["output_side"], hi - lo)):
        raise ValueError("Non-additive path decomposition")
    return result


def report(tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Express accuracy in points, other metrics on the native scale. Log loss gains are positive."""
    records, detail = [], []
    rng = np.random.default_rng(20261213)
    for suite, name, part, metrics in analysis._datasets(tables, basic=True):
        n = len(part)
        boot = rng.integers(n, size=(analysis.B, n), dtype=np.int32)
        for metric in metrics:
            vals = {arm: analysis._delta(part, arm, metric) for arm in COMPONENTS + SCANS}
            for tag, diff in effects(vals).items():
                stats = analysis._pair_stats(diff, boot)
                records.append(dict(suite=suite, band=name, metric=metric, tables=n, effect=tag, **stats))
                if name == "all" or name in ("binary", "multi") and metric != "acc":
                    for table, value in zip(part.dataset, diff):
                        detail.append(dict(suite=suite, dataset=table, metric=metric, effect=tag, delta=value))
    return pd.DataFrame(records), pd.DataFrame(detail)


def main() -> None:
    """Create a separate report only for verified paired interventions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--primary", type=Path, default=ROOT / "report")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    draws, scale, audit = join(args.root, args.primary, args.audit_only)
    print("Joint draws", len(draws))
    if not scale.empty:
        print(scale.groupby("direction")[["max_error", "empty_row"]].max())
    if not audit.empty:
        print(audit.groupby("parent")[["max_logit", "max_prob", "changed"]].max())
    if args.audit_only:
        return
    if args.out is None:
        parser.error("--out is required")
    folds, tables = analysis.reduce_draws(draws)
    total, detail = report(tables)
    stable = [("late", "proposed"), ("norm_common", "proposed"), ("swap_factor", "proposed"),
              ("p25_p100", "p100_p100"), ("p50_p100", "p100_p100"), ("off_p100", "p100_p100")]
    stability, persistence = analysis.stability(draws, folds, stable)
    results = dict(draws=draws, scales=scale, roundoff=audit, splits=folds, tables=tables, effects=total, by_table=detail,
                   paired=analysis.compare(tables, PAIRS), stability=stability, persistence=persistence)
    args.out.mkdir(exist_ok=False)
    for name, frame in results.items():
        frame.to_csv(args.out / f"{name}.csv", index=False)
    print(total[(total.band == "all") & (total.metric == "acc")].to_string(index=False))


if __name__ == "__main__":
    main()
