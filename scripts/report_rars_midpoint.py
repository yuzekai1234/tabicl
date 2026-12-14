"""Review a one-pass label bias on the training-only tasks.

    python scripts/report_rars_midpoint.py --confirm --out uj_mirror_replication
    python scripts/report_rars_midpoint.py --out uj_mid

The confirmation step uses only the three additional classification draws,
never a score on the official test sets. The mechanistic step uses the first
three trials and verifies the same terms against the older two-pass code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_lab import RUNS
from _rars_midpoint_bias import FIELDS, PLANS, SAME
from _rars_reg_data import file_hash
from report_rars_cascade import _classroom
from report_rars_mirror import _prediction
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _continuous, _improvement
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Compare independent readouts under the same natural width and the exact same bias.
KEY = ["suite", "dataset", "metric", "trial", "arm"]
PAIRS = {
    "natural": ("old", None), "base_pad": ("base_pad", None), "pad": ("pad", "old"),
    "write": ("pad", "base_pad"), "bias_only": ("base_uniform", "base_pad"),
    "bias": ("uniform", "pad"), "write_with_bias": ("uniform", "base_uniform"),
    "both": ("uniform", "base_pad"), "full_vs_natural": ("uniform", "old"),
    "full_vs_off": ("uniform", None),
    "fitted": ("fitted", "pad"), "error": ("error", "pad"),
    "reverse": ("reverse", "pad"), "shuffled": ("shuffled", "pad"),
    "vs_reverse": ("uniform", "reverse"), "vs_shuffled": ("uniform", "shuffled"),
    "support": ("support", "pad"), "query": ("query", "pad"),
    "early": ("early", "early_pad"), "late": ("late", "late_pad"),
}


def _confirm() -> tuple[dict[str, pd.DataFrame], dict]:
    draws, _ = _prediction(6)
    sub = draws[(draws.family == "classification") & (draws.repeat >= 4)].copy()
    expected = (4, 5, 6)
    if (set(sub.repeat) != set(expected) or not sub.groupby(KEYS).size().eq(3).all()
            or sub[["dataset", "suite"]].drop_duplicates().shape[0] != 238):
        raise ValueError("Unbalanced second set of training-only splits")
    data = sub.drop(columns=["repeat", "trial"]).groupby(KEYS, as_index=False).mean(numeric_only=True)
    totals, repeats = _aggregate(data), _aggregate(sub, False)

    def subset(frame: pd.DataFrame) -> pd.DataFrame:
        return frame[frame.metric.eq("auc") & frame.arm.eq("uniform") & frame.contrast.eq("moment_fixed60")
                     & frame.band.eq("tabarena")]

    row, = subset(totals).to_dict("records")
    seeds = subset(repeats)
    if row["tables"] != 30 or len(seeds) != 3 or not seeds.tables.eq(30).all():
        raise ValueError("Wrong AUC population")
    good = int((seeds.gain > 0.).sum())
    allow = row["gain"] > 0. and row["wins"] > row["losses"] and good >= 2
    decision = dict(positive_draws=good, auc=row["gain"], wins=row["wins"], losses=row["losses"], eligible=allow)
    return dict(summary=totals, stability=repeats, tables=data), decision


def _pairs(raw: pd.DataFrame, previous: pd.DataFrame, continuous: bool) -> pd.DataFrame:
    columns = ["candidate", "candidate_r2"] if continuous else ["candidate"]
    keys = KEY+["contrast"]
    same = [*SAME, "old"]

    def take(df: pd.DataFrame) -> pd.DataFrame:
        return df[df.arm.isin(same)].set_index(keys, verify_integrity=True)[columns].sort_index()

    if not take(raw).equals(take(previous)):
        raise ValueError("A one-pass endpoint did not match the previous scores")
    modes = {"write_w0": "fixed0", "write_w1": "fixed1"} if continuous else {"write": "fixed60"}
    modes.update(unfused_vs_locked="unfused")
    values = []
    for label, name in modes.items():
        rows = raw[raw.contrast.eq(label)]
        if set(rows.arm) != {"old", *PLANS}:
            raise ValueError(("Missing arm", label, set(rows.arm)))
        ref = rows.set_index(KEY, verify_integrity=True)
        for arm, (x, y) in PAIRS.items():
            if y is None and name == "unfused":
                continue
            item = rows[rows.arm.eq(x)].copy()
            if y is not None:
                control = ref.loc[item.assign(arm=y).set_index(KEY).index]
                for k in columns:
                    item[k.replace("candidate", "reference")] = control[k].to_numpy()
            values.append(item.assign(arm=arm, contrast=name))
    return pd.concat(values, ignore_index=True)


# ---- Count extra QK and AV work with a head-width padding of eight, no extra keys.
def _check(row: dict, data: torch.Tensor, views: int, size: int) -> dict:
    k, q = int(row["k"]), int(row["q"])
    if (k != (row["n"]+3)//4 or data.shape != (views, len(PLANS), len(FIELDS))
            or data.dtype != torch.long or not torch.all(data == data[0])):
        raise ValueError("Different keys or view configurations")
    extra = 8*((size+7)//8)
    for (layer, _), actual in zip(PLANS.values(), data[0].tolist(), strict=True):
        _, h, _, _, d, _, _ = actual
        cost = 4*h*(q+k)*k*extra
        if min(h, d) < 1 or [layer, h, q+k, k, d, extra, cost] != actual:
            raise ValueError("Incorrect attention accounting")
    return dict(suite=row["suite"], dataset=row["dataset"], trial=row["trial"], n=row["n"], k=k, q=q, views=views,
                width=size, padded=extra, heads=h, native=d, additional_matrix=cost*views)


def _costs() -> pd.DataFrame:
    records = []
    for i in (1, 2, 3):
        folder = RUNS / f"qmid{i}"
        for row in _classroom(folder.name).values():
            obj = torch.load(folder / f"{row['id']}.pt", map_location="cpu", weights_only=True)
            records.append(dict(family="classification", **_check(row, obj, 1+(row["c"] > 10), row["c"])))
    for task, trial in schedule(["internal"]):
        row = torch.load(result_path(ROOT / "rmid1", task, trial), map_location="cpu", weights_only=True)
        records.append(dict(family="regression", **_check(row, row["similarity"], row["diagnostics"]["views"], 32)))
    costs = pd.DataFrame(records)
    if len(costs) != 912 or costs.duplicated(["family", "suite", "dataset", "trial"]).any():
        raise ValueError("Incomplete matrix work")
    return costs

# ---- Subtract on one table denominator. Never add relative improvements with different references.
def _interactions(frame: pd.DataFrame) -> pd.DataFrame:
    items = []
    idx = [k for k in KEYS if k != "arm"]
    if "trial" in frame:
        idx.extend(["trial", "repeat"])
    by = frame.set_index([*idx, "arm"], verify_integrity=True).sort_index()
    windows = (("label_interaction", "bias", "fitted", "error"),
               ("receiver_interaction", "bias", "support", "query"),
               ("operator_interaction", "both", "write", "bias_only"))
    for tag, full, a, b in windows:
        base, first, second = (by.xs(key, level="arm").copy() for key in (full, a, b))
        if (not first.index.equals(base.index) or not second.index.equals(base.index)
                or not first.reference.equals(base.reference) or not second.reference.equals(base.reference)):
            raise ValueError("Nonidentical interaction baselines")
        base["arm"] = tag
        base["gain"] = base.gain-first.gain-second.gain
        if "delta_r2" in base:
            base["delta_r2"] = base.delta_r2-first.delta_r2-second.delta_r2
        # Not an actual candidate forecast. Avoid interpreting pseudo-RMSE or NLL as a prediction.
        for col in ("candidate", "reference", "symmetric", "log_gain", "candidate_r2", "reference_r2"):
            if col in base:
                base[col] = np.nan
        items.append(base.reset_index())
    return pd.concat([frame, *items], ignore_index=True)


def _study() -> tuple[dict[str, pd.DataFrame], dict]:
    cost = _costs()
    data = []
    for continuous in (False, True):
        if continuous:
            raw, prev = (_continuous(name) for name in ("rmid1", "rmirror1"))
        else:
            raw, prev = (_categorical(name, 3) for name in ("qmid", "qmirror"))
        data.append(_pairs(pd.DataFrame(raw), pd.DataFrame(prev), continuous))
    pairs = pd.concat(data, ignore_index=True)
    if (pairs.duplicated([*KEYS, "trial"]).any() or not pairs.groupby(KEYS).size().eq(3).all()
            or len(pairs[["family", "suite", "dataset"]].drop_duplicates()) != 304):
        raise ValueError("Missing or repeated scores")
    tables = pairs.drop(columns=["repeat", "trial"]).groupby(KEYS, as_index=False).mean(numeric_only=True)
    results = _interactions(_improvement(tables))
    totals = _aggregate(results)
    repeat = _aggregate(_interactions(_improvement(pairs)), False)
    row, = totals[(totals.metric == "rmse") & (totals.contrast == "fixed0")
                  & (totals.arm == "bias") & (totals.band == "all")].to_dict("records")
    eligible = (row["wins"] > row["losses"] and row["remove_best"] > 0.
                and row["symmetric"] > 0. and row["delta_r2"] >= 0.)
    return dict(summary=totals, stability=repeat, tables=results, costs=cost), dict(
        checked_trials=len(cost), matched_prior=list(SAME), eligible_regression=eligible,
    )


def main() -> None:
    """Report the new AUC panel separately from the previously seen trials."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Invalid output")
    frames, record = _confirm() if args.confirm else _study()
    dest = ROOT / args.out
    dest.mkdir(exist_ok=False)
    for label, values in frames.items():
        values.to_csv(dest / f"{label}.csv", index=False, float_format="%.17g", lineterminator="\n")
    record.update(confirmation=args.confirm, script=file_hash(Path(__file__)),
                  files={f.name: file_hash(f) for f in dest.glob("*.csv")})
    (dest / "manifest.json").write_text(json.dumps(record, sort_keys=True, indent=2)+"\n")
    print(record)


if __name__ == "__main__":
    main()
