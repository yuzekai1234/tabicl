"""Summarize equal-distance changes of support correspondence in the two internal panels.

    python scripts/report_rars_condition.py --out uj_condition

Read all scores and compare both signs in score space. Make differences
additive by keeping a single denominator per table and readout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_condition import ARMS, KINDS, STATS
from _rars_lab import RUNS
from _rars_reg_data import file_hash
from report_rars_cascade import _classroom
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _continuous, _improvement
from report_rars_unified_catalog import classification_run
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Original condition diagnostics are computed at the precision actually passed to the model
def _check(row: dict, data: torch.Tensor, family: str, views: int) -> list[dict]:
    k = (row["n"]+3)//4
    if (k != row["k"] or data.shape != (views, 2, 2, len(STATS)) or data.dtype != torch.float64
            or not torch.isfinite(data).all() or views < 1):
        raise ValueError("Bad measurement, precision or support budget")
    values = []
    for i, view in enumerate(data.tolist()):
        for fold, block in enumerate(view):
            for kind, record in zip(KINDS, block, strict=True):
                x = dict(zip(STATS, record, strict=True))
                tol = 5.e-6
                if (x["rows"] != (k+1-fold)//2 or not 0 <= x["rank"] < x["rows"]
                        or not 0. <= x["explained"] <= 1.+tol
                        or not 0. <= x["motion"] <= 2.+tol
                        or max(x["hold_error"], x["gram_error"], x["distance_error"]) > tol
                        or abs(x["motion"]-2.*min(x["paired"], x["free"])) > tol
                        or abs(x["motion"]-x["actual"]) > tol):
                    raise ValueError(("Bad operator", x))
                values.append(dict(family=family, suite=row["suite"], dataset=row["dataset"], trial=row["trial"],
                                   n=row["n"], k=k, view=i, fold=fold, kind=kind, **x))
    return values


def _replayed() -> dict:
    """Verify every successful original score against the clean re-execution after a GPU allocation failure."""
    prior = RUNS / "qcondition3"
    if not prior.exists() or classification_run("qcondition", "3") == prior.name:
        return dict(retried=[], identical=0)
    records = [json.loads(line) for path in sorted(prior.glob("part_*.jsonl")) for line in path.read_text().splitlines()]
    retry = _classroom(classification_run("qcondition", "3"))
    if len(records) != 238 or {r["id"] for r in records} != set(retry):
        raise ValueError("Incomplete development retry")
    failed = []
    for row in records:
        key = row["id"]
        if "error" in row:
            if "out of memory" not in row["error"].lower() or retry[key]["dataset"] != row["dataset"]:
                raise ValueError(("Unexpected failed task", key))
            failed.append(key)
        elif any(row[t] != retry[key][t] for t in ("trial", "holdout", "seed", "assigned", "key", "scores")):
            raise ValueError(("Original score or selection changed", key))
    return dict(retried=sorted(failed), identical=238-len(failed))


def _receipts() -> pd.DataFrame:
    values = []
    for i in (1, 2, 3):
        folder = RUNS / classification_run("qcondition", str(i))
        for row in _classroom(folder.name).values():
            data = torch.load(folder / f"{row['id']}.pt", map_location="cpu", weights_only=True)
            values.extend(_check(row, data, "classification", 1+(row["c"] > 10)))
    for task, trial in schedule(["internal"]):
        row = torch.load(result_path(ROOT / "rcondition1", task, trial), map_location="cpu", weights_only=True)
        if row["protocol"] != "single" or row["mode"] != "condition":
            raise ValueError("Wrong regression comparison")
        values.extend(_check(row, row["similarity"], "regression", row["diagnostics"]["views"]))
    receipts = pd.DataFrame(values)
    keys = ["family", "suite", "dataset", "trial"]
    if (receipts.duplicated([*keys, "view", "fold", "kind"]).any()
            or len(receipts[keys].drop_duplicates()) != 912):
        raise ValueError("Incomplete intervention records")
    return receipts


# ---- A positive result always means that the left arm in the recipe was better
def _contrasts(fused: bool) -> dict[str, tuple[str, str | None]]:
    result = {"filter": ("filter", "old"), "support": ("old", "query"),
              "filter_queries": ("filter", "score_projection")}
    if fused:
        result.update(write=("old", None), query=("query", None), filter_write=("filter", None))
    for b in KINDS:
        hold, free = b+"_hold", b+"_free"
        proj, detail = b+"_projection", b+"_detail"
        result.update({
            b+"_loss_hold": ("old", hold), b+"_loss_free": ("old", free),
            b+"_preserved": (hold, free), b+"_projection": (proj, "query"),
            b+"_detail": (detail, "query"), b+"_remove_detail": (proj, "old"),
            b+"_remove_moment": (detail, "old"),
        })
        for s in ("plus", "minus"):
            result[b+"_preserved_"+s] = (hold+"_"+s, free+"_"+s)
            result[b+"_loss_hold_"+s] = ("old", hold+"_"+s)
    return result


def _pairs(records: pd.DataFrame, real: bool) -> pd.DataFrame:
    arms = ["candidate", "candidate_r2"] if real else ["candidate"]
    scores = arms+[k.replace("candidate", "reference") for k in arms]
    routes = {"write_w0": "fixed0", "write_w1": "fixed1"} if real else {"write": "fixed60"}
    routes["unfused_vs_locked"] = "unfused"
    out = []
    for route, name in routes.items():
        keys = [c for c in KEYS if c not in ("arm", "contrast")]+["repeat", "trial"]
        rows = records[records.contrast == route].copy()
        if (set(rows.arm) != set(ARMS) or not rows.groupby(keys).size().eq(len(ARMS)).all()
                or not np.isfinite(rows[scores]).all().all()):
            raise ValueError(("Incomplete treatment", route))
        data = rows.set_index([*keys, "arm"], verify_integrity=True).sort_index()
        anchor = data.xs("old", level="arm").copy()
        pool = {key: data.xs(key, level="arm")[scores] for key in ARMS}
        for frame in pool.values():
            if (not frame.index.equals(anchor.index)
                    or not anchor[scores[len(arms):]].equals(frame[scores[len(arms):]])):
                raise ValueError("Unpaired reference arm")
        for b in KINDS:
            for t in ("hold", "free"):
                key = b+"_"+t
                pool[key] = (pool[key+"_plus"]+pool[key+"_minus"])*.5
        for code, (left, right) in _contrasts(name != "unfused").items():
            part = anchor.copy()
            part["arm"], part["contrast"], part["original"] = code, name, anchor.candidate
            for col in arms:
                part[col] = pool[left][col]
                if right:
                    part[col.replace("candidate", "reference")] = pool[right][col]
            out.append(part.reset_index())
    return pd.concat(out, ignore_index=True)


def _gains(frame: pd.DataFrame) -> pd.DataFrame:
    result = _improvement(frame)
    real = result.metric.eq("rmse")
    if real.any():
        g = result[real]
        if (g.original <= 0.).any():
            raise ValueError("Nonpositive original RMSE")
        result.loc[real, "gain"] = 100.*(g.reference-g.candidate)/g.original
    index = [key for key in KEYS if key != "arm"]+(["trial"] if "trial" in result else [])
    p = result.pivot(index=index, columns="arm", values="gain")
    for b in KINDS:
        if not np.allclose(p[b+"_loss_free"], p[b+"_loss_hold"]+p[b+"_preserved"], rtol=0., atol=1.e-10):
            raise ValueError("Changed denominators")
    return result


# ---- Apply only the previously specified filters on development data
def _decision(summary: pd.DataFrame) -> dict:
    candidate = summary[summary.arm == "filter"]
    main = candidate[(candidate.contrast == "fixed60") & ((candidate.band == "tabarena")
                     | ((candidate.band == "talent") & (candidate.metric == "accuracy")))]
    rows = main[main.band == "talent"].to_dict("records")
    if len(main) != 4 or len(rows) != 1 or rows[0]["tables"] != 200:
        raise ValueError("Wrong classification population")
    eligible = int((main.gain > 0.).sum()) >= 3 and rows[0]["wins"] > rows[0]["losses"]
    row, = candidate[(candidate.contrast == "fixed0") & (candidate.band == "all")].to_dict("records")
    real = (row["tables"] == 66 and row["wins"] > row["losses"] and row["gain"] > 0.
            and row["remove_best"] > 0. and row["delta_r2"] >= 0.)
    return dict(extend_classification=eligible, extend_regression=real)


def main() -> None:
    """Keep all scores and diagnostics including unmatched effects and negative cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError(args.out)
    replay = _replayed()
    receipts = _receipts()
    a = _pairs(pd.DataFrame(_categorical("qcondition", 3)), False)
    b = _pairs(pd.DataFrame(_continuous("rcondition1")), True)
    raw = pd.concat((a, b), ignore_index=True)
    keys = ["family", "suite", "dataset", "trial"]
    if (not raw.groupby(KEYS).size().eq(3).all() or raw.duplicated([*KEYS, "trial"]).any()
            or set(raw[keys].itertuples(index=False, name=None))
            != set(receipts[keys].itertuples(index=False, name=None))):
        raise ValueError("Unbalanced development panel")
    trials = _gains(raw)
    tables = _gains(raw.drop(columns=["repeat", "trial"]).groupby(KEYS, as_index=False).mean(numeric_only=True))
    summary = _aggregate(tables)
    decision = _decision(summary)
    stability = _aggregate(trials, False)
    dest = ROOT / args.out
    dest.mkdir(exist_ok=False)
    for name, frame in dict(receipts=receipts, trials=trials, tables=tables, summary=summary, stability=stability).items():
        frame.to_csv(dest / f"{name}.csv", index=False, float_format="%.17g", lineterminator="\n")
    decision.update(replay=replay, checked_draws=912, receipts=len(receipts), script=file_hash(Path(__file__)),
                    contrasts=_contrasts(True), files={f.name: file_hash(f) for f in dest.glob("*.csv")})
    (dest / "manifest.json").write_text(json.dumps(decision, sort_keys=True, indent=2)+"\n")
    print(decision)


if __name__ == "__main__":
    main()
