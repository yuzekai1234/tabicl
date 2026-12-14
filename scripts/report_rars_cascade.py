"""Analyze the joint cascade/parity experiment. A800, training-only panel.

    python scripts/report_rars_cascade.py --out uj_cascade

All comparisons are made on the same draws. Classification and regression
have separate signs, units, groups and fixed fusion rules. Commit raw
predictions separately from this purely descriptive, paired aggregation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_cascade import CASCADE, PARITY
from _rars_lab import RUNS
from report_rars_routes import KEYS, _corr, _groups, _intervals
from study_rars_reg_bank import ROOT, result_path, schedule

TRIAL = (17, 71, 209, 337, 519, 811)
SPLIT = (541, 1699, 4111, 2731, 3517, 4921)
SRC = "GC+NV+EBH+R:sqrt"
ARMS = tuple(dict.fromkeys(CASCADE + PARITY))
PAIRS = (
    ("ff", "block_ff"), ("front", "block_front"), ("take_ff", "ff"), ("take_front", "front"),
    ("old", "front"), ("old", "ff1"), ("take", "segment1"), ("initial", "segment1"),
    ("take", "late_only"), ("take", "pp"), ("old", "neg"), ("pp", "mm"), ("pp", "pm"), ("pp", "mp"),
    ("added", "zero"), ("removed", "zero"), ("mid", "zero"), ("even", "zero"), ("even", "mid"),
    ("mismatch", "mid"), ("even", "mismatch"), ("wide_pp", "pp"), ("split0", "off"), ("split1", "pp"),
    ("split1", "from_support"), ("split1", "from_query"),
)


# ---- Every table is required. Check shared draws and historical endpoints, including fusion
def _classroom(tag: str) -> dict:
    records = {}
    for path in sorted((RUNS / tag).glob("part_*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if "error" in row or row["id"] in records:
                raise ValueError((tag, row.get("error"), row["id"]))
            records[row["id"]] = row
    if set(records) != set(range(238)):
        raise ValueError((tag, len(records)))
    return records


def _combine(a: dict, b: dict, origin: dict) -> dict:
    x = {name: a[name] for name in CASCADE}
    for name in PARITY:
        if name in x and x[name] != b[name]:
            raise ValueError(("Off/on disagreement", name))
        x[name] = b[name]
    for name, route in (("old", "on"), ("off", "off"), ("take", "take_a")):
        if x[name] != origin[route]:
            raise ValueError(("Different historical trajectories", name, x[name], origin[route]))
    if x["pp"] != x["take"]:
        raise ValueError("Q/K trajectory transplantation mismatch")
    return x


def _effect(x: dict, sign: float) -> dict:
    vals = {name: sign * (float(x[name]) - float(x["off"])) for name in ARMS}
    return dict(baseline=x["off"], score=x["old"], **vals,
                **{f"{a}_minus_{b}": vals[a] - vals[b] for a, b in PAIRS})


def _classes() -> list:
    data = []
    for i in range(6):
        job = ("b" if i >= 3 else "") + str(i%3+1)
        groups = [_classroom(x + job) for x in ("fca", "fpq", "uroute")]
        for idx in range(238):
            a, b, c = [rows[idx] for rows in groups]
            keys = ("suite", "dataset", "seed", "trial", "holdout", "n", "q", "k", "c", "key", "assigned")
            if not all(a[h] == b[h] == c[h] for h in keys) or (a["trial"], a["holdout"]) != (TRIAL[i], SPLIT[i]):
                raise ValueError(("Different panels or row assignments", job, idx))
            meta = {k: a[k] for k in keys}
            if a["k"] != (a["n"]+3)//4:
                raise ValueError("Budget mismatch")
            for mode in ("60", "only"):
                prefix = SRC + "/" + mode + "/"
                rows = [{k.removeprefix(prefix): v for k, v in raw[idx]["scores"].items()
                         if k.startswith(prefix)} for raw in groups]
                values = _combine(*rows)
                for j, (metric, s) in enumerate((("acc", 100.), ("logloss", -1.), ("auc", 1.))):
                    if metric == "auc" and meta["c"] != 2:
                        continue
                    x = {name: z[j] for name, z in values.items()}
                    if any(v is None for v in x.values()):
                        raise ValueError(("Missing score", job, idx, metric))
                    data.append(dict(**meta, family="classification", repeat=i+1, mode=mode, metric=metric,
                                     **_effect(x, s)))
    return data


def _regressions() -> list:
    data = []
    for task, trial in schedule(["internal"]):
        parts = [torch.load(result_path(ROOT / name, task, trial), map_location="cpu", weights_only=True)
                 for name in ("rca01", "rparity01", "reg_uroutes")]
        first, second, ref = parts
        meta = ref["meta"]
        if not all(first[h] == second[h] == v for h, v in meta.items()) or first["diagnostics"] != second["diagnostics"]:
            raise ValueError(("Regression panel mismatch", task.name, trial))
        if meta["k"] != (meta["n"]+3)//4 or first["protocol"] != "single" or second["protocol"] != "single":
            raise ValueError("Wrong regression budget or views")
        for mode in ("off", "old", "only", "adaptive"):
            sets = []
            for j, trial_data in enumerate(parts):
                prefix = ("on" if j == 2 and mode == "old" else mode) + "/"
                sets.append({k.removeprefix(prefix): v for k, v in trial_data["scores"].items() if k.startswith(prefix)})
            values = _combine(*sets)
            for metric in ("rmse", "r2"):
                x = {n: v[metric] for n, v in values.items()}
                s = -100. / max(x["off"], 1.e-12) if metric == "rmse" else 1.
                data.append(dict(**meta, c=0, family="regression", repeat=TRIAL.index(trial)+1,
                                 mode=mode, metric=metric, **_effect(x, s)))
    return data


# ---- Signed effects per draw, then per table. No treating seeds as independent cases
EFFECTS = list(ARMS) + [f"{a}_minus_{b}" for a, b in PAIRS]
CONNECT = ["query_target", "query_tv", "query_cosine", "support_tv", "support_target"]


def _segments(frame: pd.DataFrame) -> list:
    groups = _groups(frame)
    if frame.c.max() == 0:
        return groups
    for c, operator in (("multi", frame.c > 2), ("binary", frame.c == 2)):
        sample = frame[operator & (frame.n >= 16384)]
        if len(sample):
            groups.append(("long_" + c, sample))
    return groups


def _diagnostics(group: pd.DataFrame, info: dict, records: list) -> None:
    x = group.old.to_numpy()
    win, loss = x > 1.e-10, x < -1.e-10
    for name in EFFECTS:
        y = group[name].to_numpy()
        stay = ((y > 1.e-10) & win) | ((y < -1.e-10) & loss)
        switch = ((y > 1.e-10) & loss) | ((y < -1.e-10) & win)
        assoc = {"rho_" + key: _corr(y, group[key].to_numpy()) for key in CONNECT}
        records.append(dict(**info, effect=name, tables=len(x), delta=y.mean(), old=x.mean(),
                            match=stay.sum(), opposite=switch.sum(), rho=_corr(x, y),
                            mae=np.abs(x-y).mean(), drift=np.abs(y).mean(), max_abs=np.abs(y).max(),
                            positive=win.sum(), negative=loss.sum(), negatives_still_negative=(stay & loss).sum(),
                            positive_mean=y[win].mean() if win.any() else np.nan,
                            negative_mean=y[loss].mean() if loss.any() else np.nan,
                            worst=group.dataset.iloc[x.argmin()], worst_old=x.min(), worst_case=y[x.argmin()],
                            best=group.dataset.iloc[x.argmax()], best_old=x.max(), best_case=y[x.argmax()], **assoc))


def report(df: pd.DataFrame, out: Path, routes: Path) -> None:
    """Align the new experiment to attention observations from the same natural trajectories."""
    if not np.isfinite(df[EFFECTS + ["score", "baseline"]].to_numpy()).all():
        raise ValueError("Non-finite contrasts")
    counts = df.groupby(KEYS + ["dataset"]).size()
    if (counts.loc["classification"] != 6).any() or (counts.loc["regression"] != 3).any():
        raise ValueError("Incomplete draws")
    if df.duplicated(KEYS + ["dataset", "repeat"]).any():
        raise ValueError("Duplicate draw")
    keys = KEYS + ["dataset"]
    values = ["n", "k", "q", "c", "baseline", "score", *EFFECTS]
    tables = df.groupby(keys, as_index=False)[values].mean()
    old = pd.read_csv(routes / "tables.csv")
    old.loc[old.family == "unified", "family"] = "classification"
    old.loc[old["mode"] == "on", "mode"] = "old"
    tables = tables.merge(old[keys + ["on", *CONNECT]], on=keys, how="left", validate="1:1")
    np.testing.assert_allclose(tables.old, tables.on, rtol=1.e-8, atol=1.e-11)
    if not np.isfinite(tables[CONNECT].to_numpy()).all():
        raise ValueError("Missing attention measurements")
    df.to_csv(out / "draws.csv", index=False)
    tables.to_csv(out / "tables.csv", index=False)
    summary, diagnostics, repeats = [], [], []
    for key, group in tables.groupby(KEYS):
        for band, subset in _segments(group):
            info = dict(zip(KEYS, key), band=band)
            if info["mode"] not in ("60", "off") and band not in ("all", "multi", "binary"):
                continue
            _intervals(summary, info, subset, EFFECTS)
            if info["mode"] in ("60", "off"):
                _diagnostics(subset, info, diagnostics)
    for key, group in df.groupby(KEYS + ["repeat"]):
        for band, subset in _segments(group):
            info = dict(zip(KEYS + ["repeat"], key), band=band, tables=len(subset))
            repeats.append(dict(**info, **subset[EFFECTS].mean().to_dict()))
    for file, records in (("summary", summary), ("diagnostics", diagnostics), ("stability", repeats)):
        pd.DataFrame(records).to_csv(out / (file + ".csv"), index=False)


def main() -> None:
    """Require all prespecified trajectories for each internal split."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--routes", default="ujroutes_all")
    p.add_argument("--reg-check", action="store_true")
    args = p.parse_args()
    if not (args.out.isidentifier() and args.routes.isidentifier()):
        raise ValueError(args.out)
    data = _regressions()
    if args.reg_check:
        print("regression records", len(data))
        return
    data.extend(_classes())
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    report(pd.DataFrame(data), out, ROOT / args.routes)
    print("verified", len(data))


if __name__ == "__main__":
    main()
