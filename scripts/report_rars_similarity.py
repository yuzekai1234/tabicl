"""A800 report for the support-identified similarity probes.

    python scripts/report_rars_similarity.py --out uj_similarity
    python scripts/report_rars_similarity.py --out uj_boost --boost
    python scripts/report_rars_similarity.py --out uj_read --readable
    python scripts/report_rars_similarity.py --out uj_scale --variant transfer
    python scripts/report_rars_similarity.py --out uj_rot --variant phase
    python scripts/report_rars_similarity.py --out uj_press --variant press
    python scripts/report_rars_similarity.py --out uj_gram --variant gram
    python scripts/report_rars_similarity.py --out uj_bilinear --variant bilinear

Every trial here is an internal one. Distinguish instrumented two-sided
interactions from purely forward options that need no alternative trajectory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_bilinear_path import ARMS as BILINEAR_ARMS, contributions
from _rars_lab import RUNS
from _rars_pre_kernel import FIELDS, MEASURES, READABLE
from _rars_similarity import BOOST, COSINES, DIAGNOSTIC, STATS
from _rars_trace_gain import ARMS as TRACE_ARMS, OPTIONS as TRACE_OPTS
from report_rars_cascade import KEYS, SPLIT, SRC, TRIAL, _classroom, _segments
from report_rars_routes import _corr, _intervals
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Three natural endpoints and two exact controls must replay
# ---- Single-call studies reuse the same inputs but have no signed donor requirement
RUNS_EXTRA = {
    "bilinear": ("qbil", "rbil01"),
    "transfer": ("qscale", "rscale02"), "phase": ("qrot", "rphase01"),
    "press": ("qpress", "rpress01"), "gram": ("gform", "rgram01"),
}
PHASE = tuple(tag+name for tag in ("", "aux_")
              for name in ("common", "local", "smooth", "narrow", "repeat", "scramble", "evidence"))
GRAM = tuple(tag+name for tag in ("flat", "quiet")
             for name in ("", "_replace", "_occupied", "_innovation", "_dual", "_polar", "_substitute", "_limited"))
PRESS = ("baseline", "isometry", "best_ridge", "column_ridge") + tuple(
    tag+name for tag in ("skill", "slope") for name in ("", "_residual", "_inverse", "_blend", "_column")
)


def _pairs(
    boost: bool, x: dict, previous: dict, sign: float, readable: bool = False, variant: str = "",
) -> dict:
    arms = READABLE if readable else BOOST if boost else DIAGNOSTIC
    if variant == "bilinear":
        arms = BILINEAR_ARMS
    elif variant:
        options = dict(phase=PHASE, gram=GRAM, press=PRESS)
        arms = TRACE_ARMS if variant == "transfer" else ("off", "old", *options[variant])
    if set(x) != set(arms):
        raise ValueError("Missing study arm")
    simple = boost or (variant and variant != "bilinear")
    for key in (("off", "old") if simple else ("off", "old", "neg", "zero", "added")):
        if x[key] != previous[key]:
            raise ValueError(("Counterfactual mismatch", key, x[key], previous[key]))
    result = {name: sign*(x[name]-x["off"]) for name in arms}
    if variant == "bilinear":
        result.update(contributions(result))
    elif variant == "transfer":
        for side in ("plain", "joint"):
            control = result[side+"_zero"]
            for suffix in TRACE_OPTS[1:]:
                key = side+"_"+suffix
                result[key+"_net"] = result[key] - control
            result[side+"_zero_drift"] = control - result["old" if side == "joint" else "off"]
            for other in ("scramble", "reverse"):
                result[side+"_trace_vs_"+other] = result[side+"_trace"] - result[side+"_"+other]
        for suffix in TRACE_OPTS:
            result["write_"+suffix] = result["joint_"+suffix] - result["plain_"+suffix]
    elif variant:
        for key in arms[2:]:
            result[key+"_vs_old"] = result[key] - result["old"]
    elif readable:
        for key in READABLE[4:]:
            result[key+"_net"] = result[key] - result["zero"]
        for kind in ("gram", "fitted", "remain"):
            for feature in ("terms", "center", "residual", "shuffled", "hidden"):
                result[f"{kind}_delta_vs_{feature}"] = result[f"{kind}_delta"] - result[f"{kind}_{feature}"]
            for feature in FIELDS:
                result[f"missing_{kind}_{feature}"] = result["added"] - result[f"{kind}_{feature}"]
    elif boost:
        for side in ("plain", "joint"):
            for suffix in ("more", "less", "front", "end", "project"):
                control = side + ("_pad" if suffix == "project" else "_zero")
                key = side+"_"+suffix
                result[key+"_net"] = result[key] - result[control]
            result[side+"_zero_drift"] = result[side+"_zero"] - result["old" if side == "joint" else "off"]
            result[side+"_pad_drift"] = result[side+"_pad"] - result["old" if side == "joint" else "off"]
        for suffix in ("more", "less", "front", "end", "project"):
            result["write_"+suffix] = result["joint_"+suffix] - result["plain_"+suffix]
    else:
        for name in DIAGNOSTIC[4:]:
            if name == "gram_zero":
                continue
            result[name+"_net"] = result[name] - result["gram_zero" if name.startswith("gram") else "zero"]
        for name in ("read_q", "read_k", "read_both", "unread", "gram", "late"):
            result["missing_"+name] = result["added_net"] - result[name+"_net"]
        result["sign"] = result["gram"] - result["gram_reverse"]
    if variant == "phase":
        # The second projection seed was named "repeat" in both archives.
        # Reserve repeat for the actual draw id in the merged data.
        for label in ("", "aux_"):
            result[label+"local_vs_scramble"] = result[label+"local"]-result[label+"scramble"]
            result[label+"local_vs_common"] = result[label+"local"]-result[label+"common"]
        result["phase_repeat"] = result.pop("repeat")
        result["phase_repeat_vs_old"] = result.pop("repeat_vs_old")
    return result


def _append(records: list, meta: dict, trace: torch.Tensor, readable: bool) -> None:
    if readable:
        if (trace.ndim != 3 or trace.shape[1:] != (len(FIELDS), len(MEASURES))
                or not torch.isfinite(trace).all() or (trace[:, :, 0] > 1.00001).any()):
            raise ValueError("Invalid matched subspace trace")
        for name, vector in zip(FIELDS, trace.mean(0).numpy(), strict=True):
            records.append(dict(**meta, field=name, **dict(zip(MEASURES, vector, strict=True))))
        return
    if trace.ndim != 4 or trace.shape[1] != 12 or trace.shape[-1] != len(STATS):
        raise ValueError("Unexpected trace")
    if not torch.isfinite(trace).all():
        raise ValueError("Nonfinite observation")
    values = trace.double().numpy()
    if abs(values[..., :len(COSINES)]).max() > 1.00001:
        raise ValueError("Invalid cosine")
    for j in range(12):
        for h in range(values.shape[2]):
            vector = values[:, j, h]
            stats = dict(zip(STATS, vector.mean(0), strict=True))
            for name in ("row_product_evidence", "row_product_delta", "row_product_raw",
                         "row_change_evidence", "both_product_evidence", "both_product_delta"):
                stats["power_"+name] = np.square(vector[:, STATS.index(name)]).mean()
            records.append(dict(**meta, layer=j+1, head=h+1, views=len(vector), **stats))


def classes(boost: bool, observed: list, readable: bool = False, variant: str = "") -> list:
    """Check each scored arm and inputs against the immutable parity study."""
    records = []
    for t in range(1, 4):
        prefix = "qread" if readable else "qboost" if boost else "qsim"
        run = (RUNS_EXTRA[variant][0] if variant else prefix) + str(t)
        ref, rows = _classroom(f"fpq{t}"), _classroom(run)
        for idx, row in rows.items():
            keys = ("suite", "dataset", "n", "k", "q", "c", "holdout", "trial", "key", "assigned")
            if not all(row[k] == ref[idx][k] for k in keys) or (row["trial"], row["holdout"]) != (TRIAL[t-1], SPLIT[t-1]):
                raise ValueError("Different evidence, support or validation rows")
            meta = dict(family="classification", repeat=t, **{k: row[k] for k in keys[:-2]})
            if not boost and not variant:
                path = RUNS / run / f"{idx}.pt"
                _append(observed, meta, torch.load(path, map_location="cpu", weights_only=True), readable)
            for mode in ("60", "only"):
                prefix = f"{SRC}/{mode}/"
                for j, (metric, sign) in enumerate((("acc", 100.), ("auc", 1.), ("logloss", -1.))):
                    if metric == "auc" and meta["c"] != 2:
                        continue
                    pos = (0, 2, 1)[j]
                    x, previous = [{key.removeprefix(prefix): a[pos] for key, a in item["scores"].items()
                                    if key.startswith(prefix)} for item in (row, ref[idx])]
                    records.append(dict(**meta, mode=mode, metric=metric, **_pairs(boost, x, previous, sign, readable, variant)))
    return records


def regressions(boost: bool, observed: list, readable: bool = False, variant: str = "") -> list:
    """Use the same three training-only draws, with both fixed donors."""
    data = []
    for task, trial in schedule(["internal"]):
        tag = "rread01" if readable else "rboost01" if boost else "rsim01"
        if variant:
            tag = RUNS_EXTRA[variant][1]
        a, b = (torch.load(result_path(ROOT / key, task, trial), map_location="cpu", weights_only=True)
                for key in (tag, "rparity01"))
        if variant == "transfer" and (ROOT/"rscale01").is_dir():
            pilot = torch.load(result_path(ROOT/"rscale01", task, trial), map_location="cpu", weights_only=True)
            if pilot["scores"] != a["scores"]:
                raise ValueError("Transfer replay differs after module rename")
        keys = ("suite", "dataset", "n", "k", "q", "trial")
        if not all(a[key] == b[key] for key in (*keys, "protocol", "diagnostics")) or a["protocol"] != "single":
            raise ValueError("Different regression inputs")
        meta = dict(family="regression", c=0, repeat=TRIAL.index(trial)+1, **{key: a[key] for key in keys})
        if not boost and not variant:
            _append(observed, meta, a["similarity"], readable)
        for mode in ("off", "old", "adaptive", "only"):
            prefix = mode + "/"
            for metric in ("rmse", "r2"):
                x, previous = [{key.removeprefix(prefix): z[metric] for key, z in record["scores"].items()
                                if key.startswith(prefix)} for record in (a, b)]
                s = -100./max(x["off"], 1.e-12) if metric == "rmse" else 1.
                data.append(dict(**meta, mode=mode, metric=metric, **_pairs(boost, x, previous, s, readable, variant)))
    return data


# ---- Pool repetitions first. Intervals and associations use tables as the sampling unit
def _observations(data: pd.DataFrame, out: Path) -> pd.DataFrame:
    ids = ["family", "suite", "dataset"]
    columns = list(STATS) + [k for k in data if k.startswith("power_")]
    data.to_csv(out / "observations.csv", index=False)
    group = data.groupby(ids + ["layer", "head"], as_index=False)[columns].mean()
    for name, sub in (("heads", ["layer", "head"]), ("layers", ["layer"])):
        profile = group.groupby(["family", "suite", *sub], as_index=False)[columns].mean()
        profile.to_csv(out / (name + ".csv"), index=False)
    per_table = group.groupby(ids, as_index=False)[columns].mean()
    per_table.to_csv(out / "alignment.csv", index=False)
    return per_table


def report(data: pd.DataFrame, observations: list, out: Path) -> None:
    """Report net effects against wide/zero kernel controls."""
    keys = KEYS + ["dataset"]
    effects = [k for k in data.loc[:, "off":] if k != "holdout"]
    if (data.groupby(keys).size() != 3).any() or data.duplicated(keys + ["repeat"]).any():
        raise ValueError("Missing or duplicated row")
    data.to_csv(out / "draws.csv", index=False)
    group = data.groupby(keys, as_index=False)[["n", "k", "c", *effects]].mean()
    if observations:
        observed = _observations(pd.DataFrame(observations), out)
        group = group.merge(observed, on=["family", "suite", "dataset"], how="left", validate="m:1")
        if not np.isfinite(group[list(STATS)].to_numpy()).all():
            raise ValueError("Missing readout alignment")
    group.to_csv(out / "tables.csv", index=False)
    summary, associations = [], []
    for key, frame in group.groupby(KEYS):
        for band, panel in _segments(frame):
            info = dict(zip(KEYS, key), band=band)
            if info["mode"] not in ("60", "off") and band not in ("all", "binary", "multi"):
                continue
            _intervals(summary, info, panel, effects)
            if info["mode"] not in ("60", "off"):
                continue
            for name in effects:
                y = panel[name].to_numpy()
                x = panel.old.to_numpy()
                negative, positive = x < -1.e-10, x > 1.e-10
                more = {}
                if observations:
                    more = {key: _corr(panel[key].to_numpy(), y) for key in (
                        "row_product_evidence", "row_product_delta", "row_change_evidence", "power_row_product_evidence")}
                    more["rho_added"] = _corr(panel.added_net.to_numpy(), y)
                associations.append(dict(**info, effect=name, tables=len(panel), delta=y.mean(), rho_old=_corr(x, y),
                                         positive=positive.sum(), negative=negative.sum(),
                                         pos_mean=y[positive].mean() if positive.any() else np.nan,
                                         neg_mean=y[negative].mean() if negative.any() else np.nan, **more))
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(associations).to_csv(out / "associations.csv", index=False)
    data.groupby(KEYS+["repeat"], as_index=False)[effects].mean().to_csv(out / "stability.csv", index=False)


def main() -> None:
    """Run a complete experiment, optionally auditing the regression endpoints first."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--boost", action="store_true")
    mode.add_argument("--readable", action="store_true")
    mode.add_argument("--variant", choices=tuple(RUNS_EXTRA), default="")
    p.add_argument("--reg-only", action="store_true")
    args = p.parse_args()
    if not args.out.isidentifier():
        raise ValueError(args.out)
    observed = []
    data = regressions(args.boost, observed, args.readable, args.variant)
    if not args.reg_only:
        data.extend(classes(args.boost, observed, args.readable, args.variant))
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    if args.readable:
        stats = pd.DataFrame(observed)
        stats.to_csv(out / "rank_receipts.csv", index=False)
        stats.groupby(["suite", "field"], as_index=False)[list(MEASURES)].mean().to_csv(out / "rank.csv", index=False)
    report(pd.DataFrame(data), [] if args.readable else observed, out)
    print("complete", len(data), "diagnostics", len(observed))


if __name__ == "__main__":
    main()
