"""Does delete-one-block stability help the pre-ICL write, holding fusion fixed?

    python scripts/report_rars_blocks.py --out uj_blocks
    python scripts/report_rars_blocks.py --out uj_blocks_check --repeat --real rblock2

Optionally read the second group of three internal classification splits or a
multiview regression run, after reporting the predeclared first comparison.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_block_injection import BASE, STATS
from _rars_lab import RUNS
from _rars_reg_data import Task, file_hash
from report_rars_cascade import _classroom
from report_rars_matched_folds import _changes, _comparisons
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _continuous
from study_rars_block_reads import NAMES, _code, _path
from study_rars_reg_bank import ROOT, result_path, schedule


CONTROLS = ("isotropic", "diagonal", "permuted", "scalar", "length", "query", "support", "bag", "half", "extrapolate")
PROBES = ("matrix", "length", "bag", "half", "extrapolate")
UNIT = ["family", "suite", "dataset", "trial"]


# ---- A separate list of three reference populations for every task and trial
def _receipt(
    row: dict, trace: torch.Tensor, group: str | Task, index: int, views: int, stats: list, costs: list,
) -> None:
    clas = isinstance(group, str)
    kind = "classification" if clas else "regression"
    label = dict(family=kind, suite=row["suite"], dataset=row["dataset"], trial=row["trial"])
    bank = torch.load(_path(group, index), map_location="cpu", weights_only=True, mmap=True)
    k, n, q = row["k"], row["n"], row["q"]
    if (bank["code"] != _code() or bank["trial"] != row["trial"] or len(bank["ids"]) != k
            or sum(bank["sizes"]) != n-k or len(set(bank["subsets"])) != 3 or k != (n+3)//4
            or len(bank["costs"]) != 3 or trace.shape != (views, 3, len(STATS))
            or trace.dtype != torch.float64 or not torch.isfinite(trace).all()):
        raise ValueError("Missing or changed block observations")
    extra = Counter()
    tree_error = 0.
    if clas:
        if any(bank[key] != row[key] for key in ("key", "assigned", "seed")):
            raise ValueError("Different discrete inputs")
        tree_error = float(np.max(bank["errors"]))
        if tree_error > 5.e-6:
            raise ValueError("Different original observations")
        for bill in bank["costs"]:
            extra.update(bill["all"])
            for family, counts in bill["trees"].items():
                extra.update({family+"_"+key: val for key, val in counts.items()})
    else:
        for bill in bank["costs"]:
            extra.update(bill)
    records = []
    for j, view in enumerate(trace.tolist()):
        for name, obs, count in zip(("a", "b", "query"), view, ((k+1)//2, k//2, k), strict=True):
            values = dict(zip(STATS, obs, strict=True))
            s, c = values["v_base"], values["v_blocks"]
            target = s/(s+c) if s > 0 else 1.
            if (values["rows"] != count or min(s, c, values["energy"]) < 0.
                    or not np.isclose(values["scalar"], target, atol=1.e-10)
                    or values["normal"] > 1.e-8 or not -1.e-8 <= values["objective"] <= 1.+1.e-8):
                raise ValueError("Invalid normal equation or measurement")
            records.append(dict(label, n=n, k=k, q=q, view=j, cohort=name, **values))
    stats.extend(records)
    # Discrete adapt is shared across views. The continuous version applies the actual target transform in each.
    adapt = [records[0]] if clas else records[::3]
    charges = {}
    for field in ("matmul", "solve"):
        measured = sum(obs["adapt_"+field] for obs in adapt)
        correction = sum(obs["matrix_"+field] for obs in records)
        charges["adapt_"+field] = measured
        charges["filter_"+field] = correction
        charges["additional_"+field] = measured+correction+extra[field]
    costs.append(dict(label, n=n, k=k, views=views, error=tree_error, **charges,
                      **{f"read_{key}": val for key, val in extra.items()}))


def _receipts(count: int, real: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    stats, costs = [], []
    for i in range(count):
        suffix = ("b" if i >= 3 else "")+str(i % 3+1)
        folder = RUNS / ("qblock"+suffix)
        for j, row in _classroom(folder.name).items():
            trace = torch.load(folder / f"{j}.pt", map_location="cpu", weights_only=True)
            _receipt(row, trace, NAMES[i], j, 1+(row["c"] > 10), stats, costs)
    for task, trial in schedule(["internal"]):
        row = torch.load(result_path(ROOT / real, task, trial), map_location="cpu", weights_only=True)
        if row["mode"] != "blocks" or row["protocol"] != ("single" if real == "rblock1" else "paper"):
            raise ValueError("Wrong regression panel")
        _receipt(row, row["similarity"], task, trial, row["diagnostics"]["views"], stats, costs)
    table, bills = pd.DataFrame(stats), pd.DataFrame(costs)
    if (len(bills) != count*238+198 or bills.duplicated(UNIT).any()
            or table.duplicated([*UNIT, "view", "cohort"]).any() or len(table) != bills.views.sum()*3):
        raise ValueError("Missing trial")
    return table, bills


# ---- Signed, paired gains on a common within-table denominator
def _decision(summary: pd.DataFrame) -> dict:
    cls = summary[summary.band.isin(["tabarena", "talent"]) & (summary.contrast == "fixed60")]
    reg = summary[(summary.band == "all") & (summary.contrast == "fixed0")]
    candidates = []
    for arm in PROBES:
        sample = cls[cls.arm == arm]
        tl, = sample[sample.band == "talent"].to_dict("records")
        if len(sample) != 4:
            raise ValueError("Missing classification metrics")
        favorable = int((sample.gain > 0.).sum())
        extend = favorable >= 3 and tl["wins"] > tl["losses"] and tl["gain"] > 0.
        row, = reg[reg.arm == arm].itertuples()
        multi = row.gain > 0. and row.remove_best > 0. and row.delta_r2 >= 0. and row.wins > row.losses
        candidates.append(dict(arm=arm, favorable=favorable, repeat_classification=bool(extend),
                               multiview_regression=bool(multi)))
    return dict(decisions=candidates)


def _aggregate_pairs(raw: pd.DataFrame, period: str) -> tuple:
    if raw.duplicated([*KEYS, "trial"]).any():
        raise ValueError("Repeated observation")
    table = raw.drop(columns=["trial", "repeat"]).groupby(KEYS, as_index=False).mean(numeric_only=True)
    tables, trials = (_changes(item, "matrix", CONTROLS) for item in (table, raw))
    return tuple(item.assign(period=period) for item in (_aggregate(tables), tables, _aggregate(trials, False)))


def main() -> None:
    """Require every predicted arm, every receipt and a successful held-out tree replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--real", choices=("rblock1", "rblock2"), default="rblock1")
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Invalid output")
    count = 6 if args.repeat else 3
    stats, bills = _receipts(count, args.real)
    groups = []
    for real, rows in [(False, _categorical("qblock", count)), (True, _continuous(args.real))]:
        pairs = _comparisons(pd.DataFrame(rows), real, primary="matrix", names=BASE, controls=CONTROLS)
        if not pairs.groupby(KEYS).size().eq(3 if real else count).all():
            raise ValueError("Incomplete paired trial set")
        groups.append(pairs)
    combined = pd.concat(groups, ignore_index=True)
    if set(combined[UNIT].itertuples(index=False, name=None)) != set(bills[UNIT].itertuples(index=False, name=None)):
        raise ValueError("Inconsistent receipts")
    summaries = [_aggregate_pairs(combined, "all")]
    if count == 6:
        first = groups[0]
        for name, sub in (("first", first[first.repeat <= 3]), ("repeat", first[first.repeat > 3])):
            summaries.append(_aggregate_pairs(sub, name))
    outputs = {key: pd.concat(series, ignore_index=True) for key, series in
               zip(("summary", "tables", "stability"), zip(*summaries, strict=True), strict=True)}
    decision = _decision(summaries[0][0])
    outputs.update(receipts=stats, costs=bills, trials=_changes(combined, "matrix", CONTROLS))
    dest = ROOT / args.out
    dest.mkdir(exist_ok=False)
    for key, frame in outputs.items():
        frame.to_csv(dest / (key+".csv"), index=False, lineterminator="\n", float_format="%.17g")
    decision.update(draws=len(bills), receipts=len(stats), script=file_hash(Path(__file__)), worker=_code(),
                    artifacts={p.name: file_hash(p) for p in dest.glob("*.csv")})
    (dest / "manifest.json").write_text(json.dumps(decision, sort_keys=True, indent=2)+"\n")
    print(decision)


if __name__ == "__main__":
    main()
