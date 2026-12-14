"""Estimate how much a held-out refit changes strong output fusion, on A800.

    python scripts/report_rars_refit_weights.py --out uj_refit_weights

Checks every existing 0.60 endpoint. No tuning on TabArena or any formal data.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from _rars_reg_run import fingerprint
from report_rars_cascade import SPLIT, SRC, TRIAL, _classroom
from report_rars_signal_trials import KEYS, META, _aggregate, _improvement
from study_rars_reg_bank import ROOT


ENDPOINTS = {
    "old/off": "late/old", "old/old": "60/old", "old/paired": "fixed_output/paired",
    "paired/off": "late/paired", "paired/old": "fixed_write/paired", "paired/paired": "60/paired",
}
PAIRS = {
    "readout": ("old/old", "paired/old"), "late_change": ("old/off", "paired/off"),
    "new_both": ("old/old", "paired/paired"), "input": ("old/old", "old/paired"),
    "after_output": ("paired/old", "paired/paired"), "after_input": ("old/paired", "paired/paired"),
    "original_write": ("old/off", "old/old"), "write": ("paired/off", "paired/old"),
    "recalibrated_write": ("paired/off", "paired/paired"),
}


# ---- Same deep and shallow recipients on both sides
def _frame() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, audit = [], []
    for i in range(6):
        suffix = ("b" if i >= 3 else "")+str(i%3+1)
        original = _classroom("qrefit"+suffix)
        for j, row in _classroom("qrweight"+suffix).items():
            ref = original[j]
            if (any(row[k] != ref[k] for k in META) or (row["holdout"], row["trial"]) != (SPLIT[i], TRIAL[i])
                    or row["k"] != (row["n"]+3)//4):
                raise ValueError("Changed split, row order or support")
            base = ref["scores"]
            outside = {k for k in row["scores"] if not k.startswith(SRC+"/")}
            if outside != {"raw", "full"} or any(row["scores"][k] != base[k] for k in outside):
                raise ValueError("Changed raw/full reference endpoints")
            scores = {k.removeprefix(SRC+"/"): v for k, v in row["scores"].items() if k.startswith(SRC+"/")}
            matches = {"60/"+a: b for a, b in ENDPOINTS.items()}
            matches.update({"only/"+a: "only/"+a for a in ("old", "off", "paired")})
            if len(scores) != 21 or any(scores[a] != base[SRC+"/"+b] for a, b in matches.items()):
                raise ValueError(("Changed preexisting prediction", suffix, j))
            meta = dict(suite=row["suite"], dataset=row["dataset"], trial=row["trial"], repeat=i+1,
                        n=row["n"], c=row["c"])
            audit.append(dict(meta, k=row["k"], split=row["holdout"], key=row["key"], checks=len(matches)+len(outside)))
            metrics = [("accuracy", 0, 100.)]
            if row["suite"] == "tabarena" and row["c"] == 2:
                metrics.append(("auc", 2, 1.))
            else:
                metrics.append(("logloss", 1, 1.))
            for w in (60, 70, 80):
                get = {key: scores[f"{w}/{key}"] for key in ENDPOINTS}
                for metric, loc, scale in metrics:
                    for arm, (a, b) in PAIRS.items():
                        rows.append(dict(meta, metric=metric, family="classification", study="qrweight",
                                         protocol="internal", contrast="weight"+str(w), arm=arm,
                                         reference=scale*get[a][loc], candidate=scale*get[b][loc]))
    data = pd.DataFrame(rows)
    if (len(audit) != 1428 or not data.groupby(KEYS).size().eq(6).all()
            or data.duplicated(KEYS+["repeat"]).any()):
        raise ValueError("Incomplete observations")
    return data, pd.DataFrame(audit)


def _interaction(frame: pd.DataFrame) -> pd.DataFrame:
    part = _improvement(frame)
    keys = [k for k in KEYS if k != "arm"]+(["trial"] if "trial" in part else [])
    arms = part.pivot(index=keys, columns="arm", values="gain")
    if not np.allclose(arms.readout-arms.late_change, arms.write-arms.original_write, atol=1.e-10, rtol=0.):
        raise ValueError("Readout did not share the original trajectory")
    effect = arms.new_both-arms.input-arms.readout
    if not np.allclose(effect, arms.after_output-arms.input, atol=1.e-10, rtol=0.):
        raise ValueError("Mismatched interaction")
    return part


def _decide(summary: pd.DataFrame) -> bool:
    part = summary[(summary.contrast == "weight60") & (summary.band == "talent")].set_index(["arm", "metric"])
    acc = part.loc[("readout", "accuracy"), :]
    ll = part.loc[("readout", "logloss"), :]
    write = part.loc[("write", "accuracy"), :]
    return bool(acc.gain > 0 and acc.wins > acc.losses and ll.gain > 0 and write.gain > 0)


def main() -> None:
    """Summarize all prespecified strengths and publish a single secondary decision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Use a new folder")
    raw, receipts = _frame()
    results, decisions = [], {}
    for name, df in (("all", raw), ("first", raw[raw.repeat <= 3]), ("repeat", raw[raw.repeat > 3])):
        group = df.drop(columns=["trial", "repeat"]).groupby(KEYS, as_index=False).mean(numeric_only=True)
        tables = _interaction(group)
        summary = _aggregate(tables)
        decisions[name] = _decide(summary)
        results.append(tuple(a.assign(period=name) for a in (summary, tables, _aggregate(_interaction(df), False))))
    frames = {key: pd.concat(series, ignore_index=True) for key, series in
              zip(("summary", "tables", "stability"), zip(*results, strict=True), strict=True)}
    frames.update(receipts=receipts, trials=_interaction(raw))
    out = ROOT / args.out
    out.mkdir(exist_ok=False)
    for name, frame in frames.items():
        frame.to_csv(out / (name+".csv"), index=False, lineterminator="\n", float_format="%.17g")
    advance = decisions["all"] and decisions["repeat"]
    meta = dict(advance=advance, decisions=decisions, receipts=len(receipts), exact_checks=int(receipts.checks.sum()),
                code=fingerprint(("report_rars_refit_weights.py", "study_rars_refit_weights.py",
                                  "report_rars_signal_trials.py", "_rars_paired_refit.py")),
                files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n")
    print(meta)


if __name__ == "__main__":
    main()
