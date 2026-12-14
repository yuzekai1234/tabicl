"""Aggregate post-scoring bounds on output reweighting. No predictor training.

    python scripts/report_rars_envelope.py --out results/value/envelope/report

Score averages weight tables equally. Interval estimates are numerical
brackets on the evaluated panel, *not* confidence intervals. Bootstrap
intervals on concordant changes are reported separately.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from audit_rars_envelope import ARMS, BINS, KNOTS, OUT, SPACES, interval
from study_rars_value import BASE

METRICS = ("acc", "auc", "logloss")
PANEL = {("tabarena", "acc"): 38, ("tabarena", "auc"): 30,
         ("tabarena", "logloss"): 8, ("talent", "acc"): 188}
AGREE = ("common", "common_fixed", "common_broken", "common_delta", "other_fixed", "other_broken",
         "other_delta", "rounding")
SCORES = [f"{arm}_{key}" for arm in ARMS for key in METRICS]
JOIN = ["idx", "suite", "dataset", "split", "row_key", "features", "trial", "assigned", "n", "c", "q"]


# ---- Archive alignment
def load(source: Path, ref: Path) -> pd.DataFrame:
    """Verify the complete panel before any choice of objective or diagnostic."""
    pieces, coded = [], 0
    for idx in range(1340):
        payload = json.loads((source / f"{idx}.json").read_text())
        assert payload["meta"]["idx"] == idx
        if "skip" in payload:
            if payload["skip"] != "coded" or payload["meta"]["c"] <= 10:
                raise ValueError("Missing native task")
            coded += 1
            continue
        for row in payload["rows"]:
            pieces.append(dict(**payload["meta"], **row))
    new = pd.DataFrame(pieces)
    old = pd.read_csv(ref / "draws.csv", dtype={"split": str})
    cols = JOIN + SCORES + [f"full_{key}" for key in METRICS]
    orig = old.loc[old.c <= 10, cols]
    merged = orig.merge(new, on=JOIN, validate="1:1", suffixes=("", "_recheck"))
    if coded != 12 or not len(merged) == len(new) == len(orig) == 3984:
        raise ValueError("Archive incomplete")
    for col in SCORES:
        if not np.allclose(merged[col], merged.pop(col+"_recheck"), rtol=0, atol=1.e-10):
            raise ValueError(f"Archived value mismatch in {col}")
    return merged.sort_values(["suite", "dataset", "idx", "trial"]).reset_index(drop=True)


def _metrics(suite: str, c: int) -> list[str]:
    if c > 10:
        raise ValueError("Nonlinear decoder")
    return ["acc"] + (["auc" if c == 2 else "logloss"] if suite == "tabarena" else [])


def _groups(split: str, trial: int, suite: str) -> list[str]:
    names = ["trial_"+str(trial)]
    if suite == "tabarena":
        if not split.startswith("r") or "f" not in split:
            raise ValueError(f"Unexpected repeat identifier {split}")
        names.extend(["repeat_"+split.split("f")[0], "fold_"+split])
    return names


def _scores(frame: pd.DataFrame, metric: str) -> dict:
    values = {t: float(frame[t+"_"+metric].mean()) for t in (*ARMS, "full")}
    if metric == "logloss":
        for tag in ("proposed", "late"):
            delta = frame[tag+"_logloss64"] - frame[tag+"_logloss"]
            values[tag+"_max_error"] = float(delta.abs().max())
            values[tag+"_unclipped"] = float(frame[tag+"_logloss64"].mean())
    else:
        values.update({k: float(frame[metric+"_"+k].mean()) for k in AGREE})
    return values


def _advantage(metric: str, value: float, lo: float, hi: float) -> dict:
    if hi < lo-1.e-12:
        raise ValueError("Invalid bracket")
    a, b = (lo-value, hi-value) if metric == "logloss" else (value-hi, value-lo)
    return dict(lo=lo, hi=hi, width=hi-lo, advantage_lo=a, advantage_hi=b)


def _total(
    index: tuple, kind: str, count: int, frame: pd.DataFrame, curve: np.ndarray,
) -> dict:
    suite, metric, space = index
    values = _scores(frame, metric)
    if frame.groupby("dataset").size().nunique() != 1 or frame.dataset.nunique() != count:
        raise ValueError("Unequal number of repetitions within the reported scope")
    bound = _advantage(metric, values.get("proposed_unclipped", values["proposed"]), *interval(curve, metric))
    return dict(suite=suite, metric=metric, space=space, group=kind, tables=count, draws=len(frame), **values, **bound)


# ---- Convex tangent certificate for two independent scale coefficients
def joint_temperature(losses: list[tuple]) -> dict:
    """Give a global lower bound on Log Loss on the coefficient square [0,4]^2."""
    grouped = defaultdict(list)
    for arr, weight in losses:
        grouped[arr.shape[1]].append((arr, weight))
    shards = []
    for group in grouped.values():
        x = torch.as_tensor(np.concatenate([arr for arr, _ in group]), device="cuda")
        mass = np.concatenate([np.full(len(arr), w/len(arr)) for arr, w in group])
        weights = torch.as_tensor(mass, device="cuda")
        shards.append((x, weights))
    if not np.isclose(sum(float(w.sum()) for _, w in shards), 1., rtol=0., atol=1.e-10):
        raise ValueError("Invalid aggregation mass")

    def score(theta: np.ndarray) -> tuple[float, np.ndarray]:
        coeff = torch.as_tensor(theta, device="cuda", dtype=torch.double)
        value, grad = coeff.new_zeros(()), torch.zeros_like(coeff)
        for diff, weight in shards:
            s = diff @ coeff
            value += weight @ s.logsumexp(1)
            grad += (weight[:, None, None] * s.softmax(1)[:, :, None] * diff).sum((0, 1))
        return float(value), grad.cpu().numpy()

    solution = minimize(score, np.array([.4, .6]), method="L-BFGS-B", bounds=[(0., 4.)]*2,
                        jac=True, options=dict(gtol=1.e-11, ftol=1.e-14))
    x = solution.x
    value, grad = score(x)
    # Convexity lower-bounds the entire box even if line search terminates early.
    bound = float(value + (np.minimum(0., 4.*grad) - x*grad).sum())
    if not (np.isfinite(bound) and 0 <= value-bound <= 1.e-7):
        raise ValueError(("Loose bound on joint temperature", value, bound))
    observed = score(np.array([.4, .6]))[0]
    return dict(lo=bound, hi=value, gap=value-bound, at_locked_outputs=observed,
                certificate_d=x[0], certificate_z=x[1], gradient_d=grad[0], gradient_z=grad[1])


def _curves(curve: np.ndarray, metric: str, count: int = 200) -> tuple:
    if metric == "logloss":
        center, slope = curve
        return (np.arange(KNOTS)+.5)/KNOTS, center-np.abs(slope)/(2*KNOTS), center
    # For display group fine bins into contiguous coarser windows.
    span = (np.arange(count)+.5)/count
    return (np.r_[0., span, 1.],
            np.r_[curve[0, -2], curve[0, :BINS].reshape(count, -1).min(1), curve[0, -1]],
            np.r_[curve[1, -2], curve[1, :BINS].reshape(count, -1).max(1), curve[1, -1]])


def _agreement(tables: pd.DataFrame) -> list[dict]:
    rows, rng = [], np.random.default_rng(20261213)
    for (suite, metric), f in tables[tables.space.eq("logit") & tables.metric.ne("logloss")].groupby(["suite", "metric"]):
        idx = rng.integers(len(f), size=(30_000, len(f)))
        for k in ("common_delta", "other_delta"):
            x = f[k].to_numpy()
            lo, hi = np.quantile(x[idx].mean(1), [.025, .975])
            rows.append(dict(suite=suite, metric=metric, scope=k, gain=x.mean(), low=lo, high=hi,
                             wins=(x > 1.e-12).sum(), ties=(np.abs(x) <= 1.e-12).sum(), losses=(x < -1.e-12).sum()))
    return rows


# ---- Stream archives by table, checks at both the draw and suite levels
def aggregate(source: Path, draws: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Bound a common coefficient globally, within a repeat and per table."""
    totals, entries, losses, rows = {}, defaultdict(list), [], []
    for (suite, name), df in draws.groupby(["suite", "dataset"]):
        metrics = _metrics(suite, int(df.c.iat[0]))
        accum = {}
        for idx, block in df.groupby("idx"):
            with np.load(source / "values" / f"{idx}.npz", allow_pickle=False) as file:
                for i in block.index:
                    r = block.loc[i]
                    groups = _groups(str(r.split), r.trial, suite)
                    for metric in metrics:
                        if metric == "logloss":
                            losses.append((file[f"loss_{r.trial}"], 1./(8*len(df))))
                        for space in SPACES:
                            key = suite, metric, space
                            x = file[f"{metric}_{space}_{r.trial}"]
                            ncol = KNOTS if metric == "logloss" else BINS+2
                            if x.shape != (2, ncol):
                                raise ValueError("Bad curve shape")
                            lo, hi = interval(x, metric)
                            if (abs(lo-r[f"{metric}_{space}_lo"]) > 1.e-12 or
                                    abs(hi-r[f"{metric}_{space}_hi"]) > 1.e-12):
                                raise ValueError("Post-score arrays changed")
                            if key not in accum:
                                accum[key] = np.zeros_like(x)
                            accum[key] += x
                            for g in ["all", *groups]:
                                pos = key, g
                                if pos not in totals:
                                    totals[pos] = np.zeros_like(x)
                                totals[pos] += x
                                entries[pos].append(i)
        for key, arr in accum.items():
            out = _total(key, "table", 1, df, arr/len(df))
            rows.append(dict(dataset=name, classes=int(df.c.iat[0]), **out))
    tables = pd.DataFrame(rows)
    overall, segments, curves = [], [], []
    for (key, kind), total in sorted(totals.items()):
        suite, metric, space = key
        subset = draws.loc[entries[key, kind]]
        count = PANEL[suite, metric]
        curve = total / len(subset)
        row = _total(key, kind, count, subset, curve)
        if kind == "all":
            select = tables[tables.suite.eq(suite) & tables.metric.eq(metric) & tables.space.eq(space)]
            if len(select) != count or abs(select.proposed.mean()-row["proposed"]) > 1.e-11:
                raise ValueError("Suite weight mismatch")
            w, l = (select.advantage_lo > 1.e-12).sum(), (select.advantage_hi < -1.e-12).sum()
            row.update(table_oracle_lo=select.lo.mean(), table_oracle_hi=select.hi.mean(),
                       table_wins=w, table_unclear=len(select)-w-l, table_losses=l)
            overall.append(row)
            x, lower, upper = _curves(curve, metric)
            curves.append(pd.DataFrame(dict(suite=suite, metric=metric, space=space, x=x, lo=lower, hi=upper)))
        else:
            segments.append(row)
    temp = joint_temperature(losses)
    summary = pd.DataFrame(overall)
    ref = summary[(summary.metric == "logloss") & (summary.space == "logit")].iloc[0]
    if abs(temp["at_locked_outputs"]-ref.late_unclipped) > 5.e-6:
        raise ValueError("Temperature diagnostic on wrong endpoints")
    temp["locked_write"] = ref.proposed_unclipped
    temp["advantage_lo"] = temp["lo"] - ref.proposed_unclipped
    temp["advantage_hi"] = temp["hi"] - ref.proposed_unclipped
    return dict(summary=summary, draws=draws, stability=pd.DataFrame(segments), tables=tables,
                agreement=pd.DataFrame(_agreement(tables)), curves=pd.concat(curves), temperature=pd.DataFrame([temp]))


def main() -> None:
    """Report original weights, per-table brackets and diagnostic event counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT)
    parser.add_argument("--primary", type=Path, default=BASE / "first")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = aggregate(args.root, load(args.root, args.primary))
    args.out.mkdir(exist_ok=False)
    for key, frame in data.items():
        frame.to_csv(args.out / f"{key}.csv", index=False)
    cols = ["suite", "metric", "space", "late", "proposed", "lo", "hi", "advantage_lo", "advantage_hi"]
    for frame in (data["summary"][cols], data["agreement"], data["temperature"]):
        print(frame.round(9).to_string(index=False))


if __name__ == "__main__":
    main()
