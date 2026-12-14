"""Paired regression input/readout calibration on the internal panel.

    python scripts/report_rars_reg_calibration.py --tag rpop1
    python scripts/report_rars_reg_calibration.py --tag rpop2 --protocol paper

Emit native means, crossed risks, both common-weight contrasts, matched
deployment results and cold-start matrix costs. Do not load any test suite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd
import torch

from _rars_reg_calibration import MAIN, MODES
from _rars_reg_run import fingerprint
from study_rars_reg_bank import ROOT, result_path, schedule
from study_rars_reg_calibration import FILES


KEYS = ["suite", "dataset"]
ARMS = ["late", "fixed", "matched", "on", "only", "write", "output", "forecast", "weight", "shallow"]
PAIRS = {
    "deployment": ("on/old", "on/{}"),
    "fixed_baseline": ("fixed/old", "fixed/{}"),
    "fixed_w0": ("late/{}", "fixed/{}"),
    "fixed_w1": ("matched/{}", "on/{}"),
    "own_weight": ("late/{}", "on/{}"),
    "native": ("only/off", "only/{}"),
    "native_change": ("only/old", "only/{}"),
    "late_change": ("late/old", "late/{}"),
    "only_write": ("fixed/old", "write/{}"),
    "only_output": ("fixed/old", "output/{}"),
    "only_forecast": ("fixed/old", "forecast/{}"),
    "only_weight": ("fixed/old", "weight/{}"),
    "refit": ("shallow/old", "shallow/{}"),
}


# ---- Receipts, per-stage costs and strict coverage
def _work(z: dict, name: str) -> dict:
    bill = z["original"]
    common = Counter(bill["omitted"])
    extra, write = Counter(), Counter()
    notes = z["notes"][name]
    if name in ("old", "penalty"):
        common.update(bill["refit"])
        common.update(bill["calibration"])
    else:
        common.update(z["refit"])
        common.update(notes["work"])
        banks = z["blocks"]
        if "small" in z:
            if len(z["small"]) != 3 or len(set(z["subsets"])) != 3:
                raise ValueError("Missing matched reference fits")
            arm = name.removeprefix("read_")
            if arm == "small":
                banks = z["small"]
            elif arm == "paired":
                banks = z["blocks"]+z["small"]
        for group in banks:
            extra.update(group)
    for group in notes["injection"]:
        write.update(group)
    neural = z["neural"]
    reader = common["matmul"] + extra["matmul"]
    return dict(neural=neural, reader=reader, extra=extra["matmul"], injection=write["matmul"],
                late=neural+reader, on=neural+reader+write["matmul"], solve=(common+extra+write)["solve"])


def _records(tag: str, protocol: str, modes: tuple, files: tuple) -> tuple[pd.DataFrame, ...]:
    code = fingerprint(files)
    scores, stats, costs, folds = [], [], [], []
    labels = {arm+"/"+mode for arm in ARMS for mode in modes} | {"only/off"}
    for task, trial in schedule(["internal"]):
        z = torch.load(result_path(ROOT / tag, task, trial), map_location="cpu", weights_only=True)
        if (z["code"] != code or z["trial"] != trial or z["suite"] != task.suite or z["dataset"] != task.name
                or z["protocol"] != protocol or set(z["scores"]) != labels or z["k"] != (z["n"]+3)//4
                or set(z["notes"]) != set(modes) or len(z["blocks"]) != 3):
            raise ValueError(("Wrong source or budget", task, trial))
        unit = dict(suite=task.suite, dataset=task.name, trial=trial, n=z["n"], k=z["k"], q=z["q"], views=z["views"])
        for endpoint, result in z["scores"].items():
            if not np.isfinite(list(result.values())).all() or result["rmse"] <= 0:
                raise ValueError("Degenerate comparison")
            scores.append(dict(unit, endpoint=endpoint, **result))
        for mode in modes:
            note = z["notes"][mode]
            if len(note["injection"]) != z["views"] or note["coeff"].shape != (3, 22) or len(note["folds"]) != 3:
                raise ValueError("Mismatched views or source counts")
            costs.append(dict(unit, mode=mode, **_work(z, mode)))
            stats.append(dict(unit, mode=mode, **{k: val for k, val in note.items() if isinstance(val, float)}))
            for idx, (coef, fields) in enumerate(zip(note["coeff"], note["folds"], strict=True)):
                folds.append(dict(unit, mode=mode, recipient=("left", "right", "query")[idx], **fields,
                                  **{"coef"+str(i): w for i, w in enumerate(coef.tolist())}))
    data = pd.DataFrame(scores)
    if len(data) != len(labels)*198 or data.duplicated(KEYS+["trial", "endpoint"]).any():
        raise ValueError("Repeated or incomplete draw")
    return data, pd.DataFrame(stats), pd.DataFrame(costs), pd.DataFrame(folds)


# ---- Compare after averaging the RMSE, never average ratios over replicated draws
def _contrast(scores: pd.DataFrame, trial: bool, modes: tuple) -> pd.DataFrame:
    keys = KEYS + (["trial"] if trial else [])
    columns = ["rmse", "mae", "r2"]
    table = scores.groupby(keys+["endpoint"])[columns].mean().unstack("endpoint")
    rows = []
    for mode in modes:
        for name, (first, second) in PAIRS.items():
            a, b = first.format(mode), second.format(mode)
            ref = table["rmse"][a]
            val = table["rmse"][b]
            rows.append(pd.DataFrame(dict(mode=mode, pair=name, before=ref, after=val, gain=100.*(1.-val/ref),
                                          dr2=table["r2"][b]-table["r2"][a],
                                          bounded=200.*(ref-val)/(ref+val),
                                          dmae=100.*(1.-table["mae"][b]/table["mae"][a]))).reset_index())
    return pd.concat(rows, ignore_index=True)


def _aggregate(g: pd.DataFrame, samples: np.ndarray | None = None) -> dict:
    x = g.sort_values(KEYS).gain.to_numpy()
    lo, hi = np.quantile(x[samples].mean(1), [.025, .975]) if samples is not None else (None, None)
    return dict(n=len(x), gain=x.mean(), lo=lo, hi=hi, median=np.median(x), dr2=g.dr2.mean(), bounded=g.bounded.mean(),
                dmae=g.dmae.mean(), wins=int((x > 0.).sum()), ties=int((x == 0.).sum()), losses=int((x < 0.).sum()),
                drop_best=(x.sum()-x.max())/(len(x)-1), drop_worst=(x.sum()-x.min())/(len(x)-1))


def _combine(tables: pd.DataFrame, trials: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, checks = [], []
    for suite in ("all", "tune", "dev"):
        subset = tables if suite == "all" else tables[tables.suite == suite]
        n = len(subset[KEYS].drop_duplicates())
        sample = np.random.default_rng(4217).integers(n, size=(10000, n))
        for (mode, pair), g in subset.groupby(["mode", "pair"]):
            if len(g) != n:
                raise ValueError("Partial table set")
            rows.append(dict(panel=suite, mode=mode, pair=pair, **_aggregate(g, sample)))
    for (mode, pair, trial), g in trials.groupby(["mode", "pair", "trial"]):
        checks.append(dict(mode=mode, pair=pair, trial=trial, **_aggregate(g)))
    return pd.DataFrame(rows), pd.DataFrame(checks)


def _choose(frame: pd.DataFrame, candidates: tuple) -> dict:
    data = frame[frame.panel == "all"].set_index(["mode", "pair"])
    decision = {}
    for name in candidates:
        row = data.loc[(name, "deployment"), :]
        fixed = data.loc[(name, "fixed_w0"), :]
        decision[name] = bool(row.gain > 0 and row.drop_best > 0 and row.dr2 >= 0 and row.wins > row.losses
                              and fixed.gain > 0)
    return decision


def report(prefix: str, modes: tuple, candidates: tuple, files: tuple, reporter: tuple, usage: str) -> None:
    """Write one archive for a predeclared internal study and verify its worker identity."""
    p = argparse.ArgumentParser(description=usage)
    p.add_argument("--tag", required=True)
    p.add_argument("--protocol", choices=["single", "paper"], default="single")
    args = p.parse_args()
    if not args.tag.isidentifier() or not args.tag.startswith(prefix):
        raise ValueError("Independent results only")
    scores, stats, costs, folds = _records(args.tag, args.protocol, modes, files)
    tables = _contrast(scores, False, modes)
    summary, stability = _combine(tables, _contrast(scores, True, modes))
    decision = _choose(summary, candidates)
    frames = dict(summary=summary, stability=stability, receipts=stats, costs=costs, tables=tables,
                  calibration=folds, scores=scores)
    out = ROOT / args.tag / "report"
    out.mkdir(exist_ok=False)
    for name, frame in frames.items():
        frame.to_csv(out / (name+".csv"), index=False, lineterminator="\n", float_format="%.17g")
    meta = dict(protocol=args.protocol, tag=args.tag, decision=decision, worker=fingerprint(files),
                reporter=fingerprint(reporter),
                artifacts={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n")
    print(summary[(summary.pair == "deployment") & (summary.panel == "all")].to_string(index=False))
    print(decision)


if __name__ == "__main__":
    report("rpop", MODES, MAIN, FILES, ("report_rars_reg_calibration.py",), __doc__)
