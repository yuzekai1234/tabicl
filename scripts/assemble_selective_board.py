"""Join certified accuracy, first-call and tail comparisons without loading labels.

    python scripts/assemble_selective_board.py --out proof_315 \
        --study uci286 external_286 access_286 tail_287 \
        --study dev299 fast_299_dev access_299_dev tail_299_dev

The main rows use the complete set of support seeds. Each time-match rule
uses seed 17 only, and excludes tables with any unmatched split from its
contrast while retaining them in the denominator. Studies are never pooled.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


# ---- One observation per deployed draw. No test rows are exported.
RESULTS = Path("/data/yzk/tabicl/results/selective")
OBS = ["suite", "dataset", "split", "trial", "point"]
CASE = ["suite", "dataset", "band", "point"]
GROUP = ["scope", "band", "point"]
FOLD = ["suite", "dataset", "split", "point"]
MATCHES = ("same_k", "near", "no_slower")
COST = ["cold_ms", "fit_ms", "predict_ms", "peak_mib"]


def _close(a, b) -> None:
    if not np.allclose(a, b, atol=1.e-8, rtol=1.e-8):
        raise ValueError("Published values disagree")


def _budget(points: pd.Series) -> pd.Series:
    frac = points.str.extract(r"^([a-z]+)([1-9][0-9]?)$")[1]
    valid = frac.notna() | points.str.fullmatch(r"full[a-z]*|stock")
    if not valid.all():
        raise ValueError("Unrecognized context size")
    return frac.fillna(100).astype(int)


def _audit(obs: pd.DataFrame, draws: pd.DataFrame) -> pd.DataFrame:
    shared = ["n", "q", "d", "c", "slots", "auc", "logloss", "acc", "brier", "ece"]
    if obs.empty or len(obs) != len(draws) or obs.duplicated(OBS).any() or draws.duplicated(OBS).any():
        raise ValueError("Missing or duplicate draw")
    a = obs.set_index(OBS).sort_index()
    b = draws.set_index(OBS).sort_index()
    if not a.index.equals(b.index) or not np.isfinite(a[shared + COST]).all().all():
        raise ValueError("Observation keys or values disagree")
    _close(a[shared], b[shared])
    paid = a.index.get_level_values("trial") == 17
    if (not paid.any() or not b.loc[~paid, COST].isna().all().all()
            or (b.loc[paid, COST] <= 0).any().any()):
        raise ValueError("Costs must come from one timing seed")
    _close(a.loc[paid, COST], b.loc[paid, COST])
    work = pd.DataFrame({
        "support_states": 12 * b.slots, "query_states": 12 * b.q,
        "support_pairs": 12 * b.slots * b.slots, "query_pairs": 12 * b.q * b.slots,
    }, index=b.index)
    k = (draws.n * _budget(draws.point) + 99) // 100
    if ((draws.slots != k).any() or (k < 1).any() or (b[work.columns] != work).any().any()
            or obs.groupby(FOLD)[COST].nunique().ne(1).any().any()):
        raise ValueError("Invalid K, per-layer work or nonidentical timing copies")
    base = obs.loc[obs.point.eq("full"), ["suite", "dataset", "split", "row_key", "n", "q", "auc", "logloss",
                                          "cold_ms"]]
    raw = obs.merge(base, on=["suite", "dataset", "split", "row_key", "n", "q"], how="left",
                    suffixes=("", "_full"), validate="many_to_one")
    if raw.auc_full.isna().any():
        raise ValueError("Full context absent for a given split")
    raw["band"] = np.where(raw.n >= 16384, "long", "medium")
    raw["d_auc"] = 100 * (raw.auc - raw.auc_full)
    raw["d_logloss"] = raw.logloss - raw.logloss_full
    raw["log_speed_cold_ms"] = np.log(raw.cold_ms_full / raw.cold_ms)
    raw["hurt02"] = raw.d_auc < -.2
    raw["hurt05"] = raw.d_auc < -.5
    raw["k"] = raw.slots
    return raw


# ---- Contrasts and coverage denominators
def _reference(point: str) -> tuple[str, str]:
    """Return only genuinely matched late and full controls, when available."""
    match = re.fullmatch(r"([a-z]+)(25|50)", point)
    if not match:
        raise ValueError("Only quarter- and half-context recipes are plotted")
    name, budget = match.groups()
    controls = {
        "dual": ("late", "fullblend"), "resolution": ("late", "fullblend"),
        "baredual": ("only", "fullblend"), "bareresolution": ("only", "fullblend"),
        "barevariance": ("only", "fullblend"), "bareroot": ("only", "fullblend"),
        "only": ("", "fullblend"), "late": ("", "fullblend"),
        "barepairresolve": ("barepairlate", "fullpair"), "barepairvariance": ("barepairlate", "fullpair"),
        "bareunionresolve": ("bareunionlate", "fullunion"), "bareunionvariance": ("bareunionlate", "fullunion"),
        "overlapresolution": ("bareunionlate", "fullunion"), "fusedresolution": ("bareunionlate", "fullunion"),
        "fusedvariance": ("bareunionlate", "fullunion"),
    }
    for mode in ("complete", "restored", "combo", "sparse", "vector", "fast", "tree", "composite", "paths"):
        for tag in ("resolution", "variance"):
            controls[mode + tag] = (mode + "late", "full" + mode)
    late, full = controls.get(name, ("", ""))
    return late + budget if late else "", full if budget == "25" else ""


def _include(rows: pd.DataFrame, points: pd.Series, table: pd.DataFrame, prefix: str) -> None:
    key = pd.MultiIndex.from_frame(rows[CASE].assign(reference=points))
    refs = table.reindex(key)
    rows[prefix + "_ref"] = np.where(refs.d_auc.notna(), points, "")
    for col in ("d_auc", "d_logloss"):
        rows[prefix + "_" + col] = refs[col].to_numpy()
    rows[prefix + "_speed"] = np.exp(refs.log_speed_cold_ms.to_numpy())


def _compare(raw: pd.DataFrame, table: pd.DataFrame, tail: pd.DataFrame, access: pd.DataFrame) -> pd.DataFrame:
    index = CASE + ["reference"]
    refs = table.set_index(index, verify_integrity=True)
    main = table[table.reference.eq("full") & table.point.str.endswith(("25", "50"))].copy()
    if main.empty or not main.point.str.match(r"^[a-z]+(25|50)$").all():
        raise ValueError("Missing or invalid operating point")
    cols = ["n", "q", "k", "auc", "logloss", "d_auc", "d_logloss", "log_speed_cold_ms", "hurt02", "hurt05"]
    # Explicitly reconstruct the order seed -> fold -> table from the draw file.
    part = raw[raw.point.isin(main.point)]
    split = part.groupby(CASE + ["split"])[cols].mean()
    grouped = split.groupby(level=CASE)
    data = grouped.mean()
    first = main.set_index(CASE, verify_integrity=True).sort_index()
    checks = tail[tail.reference.eq("full") & tail.point.isin(main.point)].set_index(CASE).sort_index()
    if not data.index.equals(first.index) or not data.index.equals(checks.index):
        raise ValueError("Incomplete table inventory")
    _close(grouped.size(), first.splits)
    _close(data[["d_auc", "d_logloss", "log_speed_cold_ms", "hurt02", "hurt05"]],
           checks[["d_auc", "d_logloss", "log_speed_cold_ms", "hurt02", "hurt05"]])
    _close(data[cols[:2] + cols[3:-2]], first[cols[:2] + cols[3:-2]])
    main = first.reset_index()
    main["k"] = data.k.to_numpy()
    main["support_states"] = 12 * main.k
    main["query_states"] = 12 * main.q
    main["support_pairs"] = grouped.k.apply(lambda a: 12 * (a * a).mean()).to_numpy()
    main["query_pairs"] = (12 * split.k * split.q).groupby(level=CASE).mean().to_numpy()
    main["speed"] = np.exp(main.log_speed_cold_ms)
    main["peak_ratio"] = np.exp(main.log_speed_peak_mib)
    for col in ("hurt02", "hurt05", "swing", "low", "high"):
        main[col] = checks[col].to_numpy()
    names = main.point.map(_reference)
    _include(main, main.point.str.replace("^[a-z]+", "subset", regex=True), refs, "subset")
    _include(main, names.str[0], refs, "late")
    _include(main, names.str[1], refs, "enhanced")
    _include(main, pd.Series(["stock"] * len(main)), refs, "stock")
    costs = access.set_index(CASE + ["rule"], verify_integrity=True)
    for action in MATCHES:
        join = pd.MultiIndex.from_frame(main[CASE].assign(rule=action))
        vals = costs.reindex(join)
        if vals.complete.isna().any() or not pd.api.types.is_bool_dtype(vals.complete):
            raise ValueError("Missing latency coverage denominator")
        _close(vals.total.to_numpy(), main.splits)
        main[action + "_matched"] = vals.matched.to_numpy()
        block = vals.where(vals.complete)
        for key in ("d_auc", "d_logloss", "fraction"):
            main[action + "_" + key] = block[key].to_numpy()
        main[action + "_speed"] = np.exp(block.log_speed.to_numpy())
    return main.drop(columns=["trial", "precision", "reference", "log_speed_cold_ms", "log_speed_peak_mib"])


def _check_summary(
    rows: pd.DataFrame, metrics: pd.DataFrame, tails: pd.DataFrame, access: pd.DataFrame,
) -> pd.DataFrame:
    mt = metrics[metrics.reference.eq("full") & metrics.point.isin(rows.point)].set_index(GROUP)
    tt = tails[tails.reference.eq("full") & tails.point.isin(rows.point)].set_index(GROUP)
    aa = access.set_index(GROUP + ["rule"])
    notes = []
    for group, part in rows.groupby(["suite", "band", "point"]):
        stat, tail = mt.loc[group], tt.loc[group]
        if len(part) != stat.units or len(part) != tail.units:
            raise ValueError("Inconsistent suite size")
        for col in ("d_auc", "d_logloss", "auc", "ref_auc", "logloss", "ref_logloss", "single_states", "single_pairs"):
            _close(part[col].mean(), stat[col])
        _close(part.d_auc.min(), stat.worst)
        _close(part.d_auc.median(), stat.median_auc)
        _close(np.exp(np.log(part.speed).mean()), stat.speed_cold_ms)
        _close(np.exp(np.log(part.peak_ratio).mean()), stat.speed_peak_mib)
        _close(part.hurt02.mean(), tail.hurt02)
        if len(part) > 1:
            _close(part.d_auc.sort_values().iloc[:-1].mean(), tail.d_auc_drop_best)
        row = dict(zip(GROUP, group))
        row.update(stat.to_dict())
        for key in ("hurt02", "hurt05", "drop_best", "d_auc_drop_best", "d_logloss_drop_best", "max_ll",
                    "max_ll_dataset", "wins_ll", "better_both", "slower_worse"):
            row[key] = tail[key]
        row["faster"] = int((part.speed > 1.).sum())
        for mode in ("subset", "late", "enhanced", "stock", *MATCHES):
            matched = part[part[mode + "_d_auc"].notna()]
            row[mode + "_count"] = len(matched)
            if mode in MATCHES:
                ref = aa.loc[(*group, mode)]
                if ref.eligible != len(part) or ref.units != len(matched):
                    raise ValueError("Incomplete split included in timing summary")
            if not len(matched):
                continue
            row[mode + "_speed"] = np.exp(np.log(matched[mode + "_speed"]).mean())
            keys = ["d_auc", "d_logloss"]
            if mode in MATCHES:
                keys.append("fraction")
            for col in keys:
                value = matched[mode + "_" + col].mean()
                row[mode + "_" + col] = value
                if mode in MATCHES:
                    _close(value, ref[col])
        notes.append(row)
    return pd.DataFrame(notes)


# ---- Keep suites separate and fingerprint each exported measurement file
def _collect(root: Path, study: list[str], hashes: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    key, run, cost, tail = study

    def read(folder: str, name: str) -> pd.DataFrame:
        path = root / folder / f"{name}.csv"
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path, low_memory=False)

    raw = _audit(read(run, "observations"), read(tail, "draws"))
    rows = _compare(raw, read(run, "tables"), read(tail, "tables"), read(cost, "tables"))
    summary = _check_summary(rows, read(run, "summary"), read(tail, "summary"), read(cost, "summary"))
    return rows.assign(study=key), summary.assign(study=key)


def main() -> None:
    """Prepare independent, checksummed evidence for the local report."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", nargs=4, action="append", required=True, metavar=("ID", "METRIC", "ACCESS", "TAIL"))
    p.add_argument("--out", required=True)
    args = p.parse_args()
    ids = [s[0] for s in args.study]
    if (len(set(ids)) != len(ids) or not all(
        re.fullmatch("[a-zA-Z0-9_]+", item) for item in [args.out] + sum(args.study, [])
    )):
        p.error("Supply distinct study IDs and plain file names")
    hashes = {}
    pairs = [_collect(RESULTS, item, hashes) for item in args.study]
    root = RESULTS / args.out
    root.mkdir(exist_ok=False)
    for key, frames in zip(("tables", "summary"), zip(*pairs)):
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(root / f"{key}.csv", index=False, mode="x")
        print(key, len(df))
    (root / "manifest.json").write_text(json.dumps(dict(studies=args.study, sha256=hashes), indent=2) + "\n")


if __name__ == "__main__":
    main()
