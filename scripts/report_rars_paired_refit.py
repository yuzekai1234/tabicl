"""Report the locked, query-only classification comparisons after paired refits.

    python scripts/report_rars_paired_refit.py --out uj_refit
    python scripts/report_rars_paired_refit.py --out uj_refit_repeat --repeat

The selected training rows, support displacements and earlier endpoints must
agree at every draw. A changed shallow result is never counted as injection.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json

import pandas as pd
import torch

from _rars_lab import RUNS
from _rars_paired_refit import MAIN, MODES
from _rars_reg_run import fingerprint
from report_rars_cascade import SRC, _classroom
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _improvement
from study_rars_paired_refit import CODE, NAMES, paired
from study_rars_reg_bank import ROOT


# ---- One cold prediction increment. Unchanged support and neural phases cancel.
def _receipts(count: int) -> tuple[pd.DataFrame, list[dict]]:
    work, more = [], []
    for i in range(count):
        folder = RUNS / ("qrefit"+("b" if i >= 3 else "")+str(i%3+1))
        for j, row in _classroom(folder.name).items():
            trial = row["trial"]
            meter = torch.load(folder / f"{j}.pt", weights_only=True, map_location="cpu")
            bank = paired(NAMES[i], j, row["key"], trial, meter["ids"], row["n"], None)
            if (bank["subsets"] != meter["subsets"] or row["assigned"] != bank["assigned"]
                    or len(meter["ids"]) != row["k"] or row["seed"] != meter["seed"]
                    or row["key"] != meter["key"] or trial != meter["trial"]
                    or set(meter["meter"]) != set(MODES) or meter["views"] != 1+(row["c"] > 10)):
                raise ValueError("Inconsistent measurement receipt")
            unit = dict(suite=row["suite"], dataset=row["dataset"], trial=trial, repeat=i+1, n=row["n"], c=row["c"])
            cost = Counter()
            for item in bank["costs"]:
                cost.update(item["all"])
                for method, counts in item["trees"].items():
                    cost.update({method+"_"+k: v for k, v in counts.items()})
            old = meter["meter"]["old"]
            labels = {k.removeprefix(SRC+"/"): v for k, v in row["scores"].items() if k.startswith(SRC+"/")}
            for tag in ("fixed_output", "fixed_write"):
                if labels[tag+"/old"] != labels["60/old"]:
                    raise ValueError("Inconsistent reference output")
            for mode in MODES:
                current = meter["meter"][mode]
                change = mode not in ("old", "query_full")
                extra = cost if change else Counter()
                data = {f"reader_{key}": val for key, val in extra.items()}
                for key in ("matmul", "solve"):
                    data["base_"+key] = old.get(key, 0)
                    data["fit_"+key] = current.get(key, 0)
                    data["extra_"+key] = extra[key]+current.get(key, 0)-old.get(key, 0)
                work.append(dict(unit, mode=mode, added_fits=3*int(change), k=row["k"], views=meter["views"], **data))
                for compare, first, second in (
                    ("shallow", "shallow/"+mode, "shallow/old"),
                    ("no_output_write", "only/"+mode, "only/off"),
                    ("paired_change", "60/"+mode, "60/paired"),
                ):
                    metrics = [("accuracy", 0, 100.)]
                    if row["suite"] == "tabarena":
                        metrics.append(("auc", 2, 1.) if row["c"] == 2 else ("logloss", 1, 1.))
                    for metric, j0, scale in metrics:
                        more.append(dict(unit, family="classification", study="qrefit", protocol="internal",
                                         metric=metric, contrast=compare, arm=mode, candidate=scale*labels[first][j0],
                                         reference=scale*labels[second][j0]))
    if len(work) != 238*count*len(MODES):
        raise ValueError("Incomplete coverage")
    return pd.DataFrame(work).fillna(0), more


def _choose(summary: pd.DataFrame) -> dict:
    decision = {}
    for mode in MAIN:
        z = summary[(summary.arm == mode) & summary.band.isin(("tabarena", "talent"))]
        vs = z[z.contrast == "vs_locked"]
        on = z[z.contrast == "write"]
        v, w = vs[vs.band == "talent"].iloc[0], on[on.band == "talent"].iloc[0]
        va, wa = vs[vs.metric == "auc"].iloc[0], on[on.metric == "auc"].iloc[0]
        if len(vs) != 4 or len(on) != 4:
            raise ValueError("Missing primary comparisons")
        decision[mode] = bool((vs.gain > 0.).sum() >= 3 and v.gain > 0. and va.gain > 0.
                              and v.wins > v.losses and w.gain > 0. and wa.gain > 0.)
    return decision


# ---- Publication and training-only gate
def main() -> None:
    """Check reference arms before averaging any metric."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--repeat", action="store_true")
    args = p.parse_args()
    if not args.out.isidentifier():
        raise ValueError(args.out)
    n = 6 if args.repeat else 3
    work, more = _receipts(n)
    raw = pd.DataFrame(_categorical("qrefit", n)+more)
    if raw.duplicated(KEYS+["repeat"]).any() or not raw.groupby(KEYS).size().eq(n).all():
        raise ValueError("Missing or duplicated scores")
    batches, decisions = [], {}
    panels = {"all": raw}
    if n == 6:
        panels.update(first=raw[raw.repeat <= 3], repeat=raw[raw.repeat > 3])
    for section, part in panels.items():
        group = part.drop(columns=["trial", "repeat"]).groupby(KEYS, as_index=False).mean(numeric_only=True)
        tables = _improvement(group)
        summary = _aggregate(tables)
        decisions[section] = _choose(summary)
        batches.append(tuple(df.assign(period=section) for df in
                             (summary, tables, _aggregate(_improvement(part), False))))
    data = {key: pd.concat(groups, ignore_index=True) for key, groups in
            zip(("summary", "tables", "stability"), zip(*batches, strict=True), strict=True)}
    data.update(costs=work, trials=_improvement(raw))
    out = ROOT / args.out
    out.mkdir(exist_ok=False)
    for key, df in data.items():
        df.to_csv(out / (key+".csv"), index=False, lineterminator="\n", float_format="%.17g")
    metadata = dict(draws=n*238, decisions=decisions, measurements=CODE,
                    code=fingerprint(("report_rars_paired_refit.py", "study_rars_refit_class.py",
                                      "_rars_paired_refit.py", "report_rars_signal_trials.py")),
                    files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2, sort_keys=True)+"\n")
    print(decisions)


if __name__ == "__main__":
    main()
