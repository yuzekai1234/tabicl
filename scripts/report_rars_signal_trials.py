"""Compare post-lock proposals on the A800 development splits only.

    python scripts/report_rars_signal_trials.py --out uj_signal
    python scripts/report_rars_signal_trials.py --out uj_signal_check --class-panels qpress --reg-panels rshr1

There is no maximization over endpoints. Collapse repeat scores before taking
RMSE ratios and resample whole tables. A donor or arm change is a separate
contrast, never part of the paired gain credited to writing evidence.
"""

from __future__ import annotations

import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from report_rars_cascade import SPLIT, SRC, TRIAL, _classroom
from report_rars_unified_catalog import classification_run
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Each family has a replayed reference arm and a small number of specific paired contrasts
CLASS = ("mpair", "qpress", "qsec", "qsrc", "qlaw", "qrad", "qpart", "qvar",
         "qlift", "qmirror", "qalign", "qmid", "qcondition", "qfoldmatch", "qcov")
REAL = (
    "rloc1", "rloc2", "rpool1", "rpool2", "rshr1", "rshr2", "rpress01", "rpress02", "rsec01", "rsrc01",
    "rpart1", "rvar1", "rlift1", "rmirror1", "ralign1", "rdisp1", "rdisp2", "rexp1", "rexp2", "rmid1",
    "rcondition1", "rfoldmatch1", "rcov1",
)
META = ("suite", "dataset", "trial", "holdout", "seed", "n", "q", "k", "c", "assigned", "key")
KEYS = ["family", "study", "protocol", "suite", "dataset", "metric", "contrast", "arm"]


def _categorical(panel: str, times: int) -> list[dict]:
    rows, columns = [], None
    for i in range(times):
        suffix = ("b" if i >= 3 else "") + str(i % 3+1)
        frozen = _classroom("fca"+suffix)
        press = _classroom("qpress"+suffix) if panel == "qvar" else None
        for idx, row in _classroom(classification_run(panel, suffix)).items():
            ref = frozen[idx]
            if not all(row[k] == ref[k] for k in META) or (row["trial"], row["holdout"]) != (TRIAL[i], SPLIT[i]):
                raise ValueError(("Inconsistent receipts", panel, i, idx))
            if row["k"] != (row["n"]+3)//4:
                raise ValueError(("Budget", panel, i, idx))
            labels = {k.removeprefix(SRC+"/"): v for k, v in row["scores"].items() if k.startswith(SRC+"/")}
            if columns is None:
                columns = set(labels)
            if set(labels) != columns:
                raise ValueError(("Missing arm", panel, idx))
            # Observation studies reuse the no-write trajectory under the old readout.
            off = "late/old" if "late/old" in labels else "60/off"
            checks = {off: "60/off", "60/old": "60/old", "only/old": "only/old"}
            for key, anchor in checks.items():
                if labels[key] != ref["scores"][SRC+"/"+anchor]:
                    raise ValueError(("Changed endpoint", panel, key, idx, i))
            if press is not None:
                for name in ("skill", "skill_residual"):
                    for route in ("60/", "only/"):
                        if labels[route+name] != press[idx]["scores"][SRC+"/"+route+name]:
                            raise ValueError(("Changed prediction shrinkage", panel, name, i, idx))
            meta = dict(family="classification", study=panel, protocol="internal", repeat=i+1,
                        **{k: row[k] for k in ("suite", "dataset", "trial", "n", "c")})
            arms = sorted(k[3:] for k in labels if k.startswith("60/") and k != "60/off")
            for arm in arms:
                source = "60/"+arm
                pair = "late/"+arm if off.startswith("late") else off
                pairs = {"vs_locked": (source, "60/old"), "write": (source, pair),
                         "unfused_vs_locked": ("only/"+arm, "only/old")}
                if pair.startswith("late"):
                    pairs["readout"] = (pair, off)
                if "fixed_write/"+arm in labels:
                    pairs["output_only"] = ("fixed_write/"+arm, "60/old")
                    pairs["injection_only"] = ("fixed_output/"+arm, "60/old")
                for contrast, (a, b) in pairs.items():
                    metrics = [("accuracy", 0, 100.)]
                    if meta["suite"] == "tabarena":
                        metrics.append(("auc", 2, 1.) if row["c"] == 2 else ("logloss", 1, 1.))
                    for name, j, scale in metrics:
                        rows.append(dict(**meta, metric=name, contrast=contrast, arm=arm,
                                         reference=labels[b][j]*scale, candidate=labels[a][j]*scale))
    return rows


def _continuous(panel: str) -> list[dict]:
    rows, columns, layout = [], None, None
    for task, trial in schedule(["internal"]):
        def retrieve(tag: str) -> dict:
            path = result_path(ROOT / tag, task, trial)
            return torch.load(path, map_location="cpu", weights_only=True)

        record = retrieve(panel)
        protocol, x = record["protocol"], record["scores"]
        if layout is None:
            columns, layout = set(x), (protocol, record["mode"])
        if set(x) != columns or layout != (protocol, record["mode"]) or protocol not in ("paper", "single"):
            raise ValueError(("Not a single arm family", panel))
        if (record["suite"], record["dataset"], record["trial"]) != (task.suite, task.name, trial):
            raise ValueError(("Task mismatch", panel, task.name))
        if "k" in record and record["k"] != (record["n"]+3)//4:
            raise ValueError(("Budget", panel, task.name))
        locked = retrieve("rf03" if protocol == "paper" else "rf04")["scores"]
        fusion = "on/locked" in x
        endpoints = (("late/locked", "off/locked", "matched/locked", "on/locked") if fusion
                     else ("off/off", "off/old", "old/off", "old/old"))
        for local, anchor in zip(endpoints, ("late", "off", "matched", "on"), strict=True):
            if x[local] != locked[anchor+"/unit_floor128"]:
                raise ValueError(("Regressor endpoint", panel, task.name, trial, local))
        if panel.startswith("rvar"):
            press = retrieve("rpress02" if protocol == "paper" else "rpress01")["scores"]
            for name in ("skill", "skill_residual"):
                for branch in ("only/", "off/", "old/", "adaptive/"):
                    if x[branch+name] != press[branch+name]:
                        raise ValueError(("Changed prediction shrinkage", panel, name, task.name, trial))
        meta = dict(family="regression", study=panel, protocol=protocol, suite=task.suite, dataset=task.name,
                    n=record["n"], c=0, repeat=TRIAL.index(trial)+1, trial=trial)
        arms = sorted(k[4:] for k in x if k.startswith("off/") and k not in ("off/off", "off/old"))
        if not fusion:
            arms.append("old")
        for arm in arms:
            if fusion:
                pairs = {"write_w0": ("off/"+arm, "late/"+arm), "write_w1": ("on/"+arm, "matched/"+arm),
                         "vs_locked": ("on/"+arm, "on/locked"), "readout": ("late/"+arm, "late/locked")}
            else:
                pairs = {"write_w0": ("off/"+arm, "off/off"), "write_w1": ("old/"+arm, "old/off"),
                         "fixed_vs_locked": ("off/"+arm, "off/old"), "vs_locked": ("adaptive/"+arm, "old/old"),
                         "unfused_vs_locked": ("only/"+arm, "only/old")}
            for contrast, (a, b) in pairs.items():
                rows.append(dict(**meta, metric="rmse", contrast=contrast, arm=arm,
                                 reference=x[b]["rmse"], candidate=x[a]["rmse"],
                                 reference_r2=x[b]["r2"], candidate_r2=x[a]["r2"]))
    return rows

# ---- Equal table weights, fixed sign convention and sensitivity to the largest favorable contribution
@lru_cache(maxsize=32)
def _weights(size: int) -> np.ndarray:
    rng = np.random.default_rng(71933)
    return rng.multinomial(size, np.full(size, 1./size), size=10000).astype(float)/size


def _improvement(frame: pd.DataFrame) -> pd.DataFrame:
    metric = frame.metric
    old, new = frame.reference, frame.candidate
    reg = metric == "rmse"
    if not np.isfinite(frame[["reference", "candidate"]]).to_numpy().all():
        raise ValueError("Non-finite metrics")
    frame = frame.copy()
    frame["gain"] = (new-old).where(metric != "logloss", old-new)
    if reg.any():
        y, x = new[reg], old[reg]
        if not (np.minimum(x, y) > 0.).all():
            raise ValueError("Invalid RMSE")
        frame.loc[reg, "gain"] = 100.*(1.-y/x)
        frame.loc[reg, "symmetric"] = 200.*(x-y)/(x+y)
        frame.loc[reg, "log_gain"] = 100.*np.log(x/y)
        frame.loc[reg, "delta_r2"] = frame.loc[reg, "candidate_r2"] - frame.loc[reg, "reference_r2"]
    return frame


def _aggregate(df: pd.DataFrame, bands: bool = True) -> pd.DataFrame:
    result = []
    base = ["family", "study", "protocol", "metric"]
    if not bands:
        base += ["repeat"]
    for key, g in df.groupby(base, sort=True):
        if key[0] == "regression":
            cuts = [("all", g)]
            if bands:
                cuts += [(name, part) for name, part in g.groupby("suite")]
        else:
            cuts = [(name, part) for name, part in g.groupby("suite")]
        if bands and key[3] in ("rmse", "accuracy"):
            cuts += [("long", g[g.n >= 16384]), ("small", g[g.n <= 1500])]
            if key[0] == "classification":
                cuts.append(("coded", g[g.c > 10]))
        for band, part in cuts:
            if part.empty:
                continue
            # The same resampled table ids must be used for every arm in the family.
            p = part.pivot(index=["suite", "dataset"], columns=["contrast", "arm"], values="gain")
            values = p.to_numpy()
            if not np.isfinite(values).all():
                raise ValueError(("Unbalanced panel", key, band))
            rows = p.columns.to_frame(index=False)
            rows["tables"] = n = len(p)
            rows["band"] = band
            rows["gain"] = values.mean(0)
            rows["median"] = np.median(values, axis=0)
            rows["wins"] = (values > 1.e-10).sum(0)
            rows["losses"] = (values < -1.e-10).sum(0)
            rows["ties"] = n - rows.wins - rows.losses
            if bands:
                rows["lo"], rows["hi"] = np.quantile(_weights(n) @ values, [.025, .975], axis=0)
                if n > 1:
                    rows["remove_best"] = (values.sum(0) - values.max(0))/(n-1)
                    rows["remove_worst"] = (values.sum(0) - values.min(0))/(n-1)
                means = ["symmetric", "log_gain", "delta_r2"] if key[0] == "regression" else ["reference", "candidate"]
                summary = part.groupby(["contrast", "arm"], sort=True)[means].mean()
                rows = rows.join(summary, on=["contrast", "arm"], validate="1:1")
            result.append(rows.assign(**dict(zip(base, key, strict=True))))
    return pd.concat(result, ignore_index=True)


def main() -> None:
    """Fail closed on any missing development table, draw or endpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--class-panels", nargs="*", choices=CLASS, default=CLASS)
    parser.add_argument("--reg-panels", nargs="*", choices=REAL, default=REAL)
    parser.add_argument("--repeat", nargs="*", choices=CLASS, default=["qpress", "qvar"])
    args = parser.parse_args()
    if not args.out.isidentifier() or not (args.class_panels or args.reg_panels):
        raise ValueError("Use a new simple folder name and at least one panel")
    sources = []
    for panel in (*args.class_panels, *args.reg_panels):
        times = 6 if panel in args.repeat else 3
        cls = panel in CLASS
        draws = pd.DataFrame(_categorical(panel, times) if cls else _continuous(panel))
        if draws.duplicated(KEYS+["repeat"]).any() or not (draws.groupby(KEYS).size() == times).all():
            raise ValueError(("Repeat mismatch", panel))
        n = draws[["suite", "dataset"]].drop_duplicates().shape[0]
        if n != (238 if cls else 66):
            raise ValueError(("Missing tables", panel, n))
        print(panel, n, len(draws), flush=True)
        sources.append(draws)
    df = pd.concat(sources, ignore_index=True)
    tables = _improvement(df.drop(columns=["trial", "repeat"]).groupby(KEYS, as_index=False).mean(numeric_only=True))
    totals, seeds = _aggregate(tables), _aggregate(_improvement(df), False)
    target = ROOT / args.out
    target.mkdir(exist_ok=False)
    for label, data in (("summary", totals), ("stability", seeds), ("tables", tables)):
        data.to_csv(target / f"{label}.csv", index=False, float_format="%.17g", lineterminator="\n")
        print(label, len(data))


if __name__ == "__main__":
    main()
