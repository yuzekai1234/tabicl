"""Audit frozen attention interventions and produce official A800 paired ledgers.

    python scripts/report_rars_formal_paths.py --panel classification --out uj_cpaths
    python scripts/report_rars_formal_paths.py --panel paper --out uj_ppaths
    python scripts/report_rars_formal_paths.py --panel single --out uj_spaths
    python scripts/report_rars_formal_paths.py --panel paper --preflight

The preflight validates emitted metadata without loading any target. The report
requires every official classification or regression trial in the chosen panel.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import lru_cache
import json
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from _rars_path_formal import FIELDS, LINKS, MEASURES, PATHS, PREDICTORS, ROLES, describe
from _rars_reg_data import CHECKSUM, SEEDS, file_hash, outcomes, score, tasks
from _rars_reg_run import destination, digest_ids, fingerprint
from _rars_routes import DIRECT
from _rars_value_ledger import METRICS, _values
from predict_rars_continuous import digest
from report_rars_union_inputs import _read, _sealed
from study_rars_reg_bank import ROOT, SOURCE
import study_rars_class_paths as cat
import study_rars_reg_paths as cont


# ---- Never use a partial primary panel and never substitute metrics from a different draw
CLASS_ARMS = ("raw", "direct") + PATHS + tuple("only_"+name for name in PATHS)
NATURAL = {"only": ("subset", "write"), "w0": ("late", "fixed"), "w1": ("matched", "proposed")}
KEY = ["suite", "dataset", "split", "trial"]
GROUP = ["suite", "donor", "metric"]
TABLE = [*GROUP, "dataset"]
ROUTE = ("on", "take_a", "block_a", "take_v", "block_v", "a", "v", "r")


def _checked_values(scores: dict) -> tuple[dict, str]:
    # A trapezoidal integral on a perfect ranking can exceed 1 by one binary64 ULP.
    # Leave the immutable original scores and ALL natural endpoints untouched.
    rounded = [name for name, values in scores.items()
               if name not in cat.ANCHORS and values["auc"] == np.nextafter(1., 2.)]
    checked = {name: dict(values, auc=1.) if name in rounded else values for name, values in scores.items()}
    return _values(checked, CLASS_ARMS), "|".join(sorted(rounded))


def _classes(preflight: bool) -> tuple[list, list]:
    ref = _read(cat.PRIMARY / "report" / "draws.csv").set_index(["idx", "trial"], verify_integrity=True)
    if len(ref) != 4020:
        raise ValueError("Primary classification count")
    code = fingerprint(cat.FILES)
    rows, records = [], []
    for idx in range(1340):
        path = cat.OUT / f"{idx}.json"
        if preflight and not path.is_file():
            continue
        batch = json.loads(path.read_text())
        sha = file_hash(path)
        if batch["main_sha"] != file_hash(cat.PRIMARY / path.name) or batch["code_sha"] != code:
            raise ValueError(("Bad parent or code", path.name))
        for row, trial in zip(batch["rows"], SEEDS, strict=True):
            parent = ref.loc[(idx, str(trial))]
            if (row["trial"] != trial or row["k"] != (parent.n+3)//4 or row["field"] != parent.evidence_hash
                    or row["weight"] != .60 or row["output"] != parent.direct_score_hash
                    or any(row[k] != parent[k] for k in cat.TAGS if k != "trial")
                    or parent.dataset != batch["meta"]["dataset"] or row["views"] != (2 if parent.c > 10 else 1)
                    or set(row["hashes"]) != set(CLASS_ARMS)):
                raise ValueError(("Draw mismatch", idx, trial))
            got, rounded = _checked_values(row["metrics"])
            for name, key in cat.ANCHORS.items():
                if (row["hashes"][name] != parent[key+"_score_hash"] or
                        any(got[name+"_"+m] != parent[key+"_"+m] for m in METRICS)):
                    raise ValueError(("Unreplayed original arm", idx, trial, key))
            common = dict(suite=parent.suite, dataset=parent.dataset, split=parent.split, trial=trial,
                          n=int(parent.n), q=int(parent.q), k=int(parent.k), views=row["views"], c=int(parent.c))
            records.append(dict(**common, idx=idx, seed=row["seed"], support=row["assigned"], evidence=row["field"],
                                sha=sha, main=batch["main_sha"], code=code, obs=row["diagnostic"],
                                rounded_auc=rounded))
            if preflight:
                continue
            for donor, prefix in (("only", "only_"), ("60", "")):
                items = ("acc", "auc" if parent.c == 2 else "logloss") if parent.suite == "tabarena" else ("acc",)
                for metric in items:
                    vals = {t: got[prefix+t+"_"+metric] for t in PATHS}
                    rows.append(dict(**common, donor=donor, metric=metric, **vals))
    return rows, records


def _load(path: Path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as fp:
        meta = json.loads(str(fp["metadata"]))
        arrays = {k: fp[k] for k in fp.files if k != "metadata"}
    keys = {"support", "responses", "alpha0", "alpha1", "reader", "train_y", "ids", *FIELDS}
    if (set(arrays) != keys or meta["hashes"] != {k: digest(v) for k, v in arrays.items()}
            or not all(np.isfinite(value).all() for value in arrays.values())
            or arrays["responses"].shape != (len(PATHS), meta["q"])
            or any(arrays[key].shape != (meta["q"],) for key in ("alpha0", "alpha1", "reader"))
            or any(np.any((arrays[k] < 0.) | (arrays[k] > 1.)) for k in ("alpha0", "alpha1"))):
        raise ValueError(("Incomplete outputs", path))
    return meta, arrays


def _regressions(protocol: str, preflight: bool) -> tuple[list, list]:
    code = fingerprint(cont.FILES)
    raw, seals = _sealed(protocol)
    ref = raw.set_index(["suite", "name", "split", "trial", "method"], verify_integrity=True)
    jobs = [t for suite in ("tabarena", "talent") for t in tasks(suite)]
    if len(jobs) != 490 or raw.protocol.nunique() != 1 or raw.protocol.iat[0] != protocol:
        raise ValueError("Regression schedule changed")
    rows, records = [], []
    for task in jobs:
        truth = None
        for part in map(str, SEEDS):
            key = (task.suite, protocol, task.name, task.split, part)
            path = destination(cont.FOLDER, task, protocol, part)
            if preflight and not path.is_file():
                continue
            seal = seals.loc[key]
            meta, arr = _load(path)
            k = len(arr["support"])
            if (meta["main_sha"] != seal.sha256 or meta["code_sha"] != code or meta["checkpoint"] != CHECKSUM
                    or digest_ids(arr["support"]) != seal.support_sha or meta["seed"] != seal.seed
                    or meta["data_sha"] != seal.data_sha or len(meta["features"]) != seal.views
                    or meta["part"] != part or meta["protocol"] != protocol or meta["bank_sha"] != SOURCE
                    or digest(arr["alpha0"]) != seal.alpha0 or digest(arr["alpha1"]) != seal.alpha1
                    or meta["evidence"] != seal.evidence or k != (meta["n"]+3)//4 or len(arr["train_y"]) != k
                    or meta["task"] != asdict(task) or meta["arms"] != list(PATHS)):
                raise ValueError(("Unmatched regression controls", key))
            common = dict(suite=task.suite, dataset=task.name, split=task.split, trial=int(part),
                          n=meta["n"], q=meta["q"], k=k, views=len(meta["features"]), c=0)
            item = dict(**common, seed=meta["seed"], support=seal.support_sha, evidence=seal.evidence, code=code,
                        sha=file_hash(path), main=meta["main_sha"], alpha0=seal.alpha0, alpha1=seal.alpha1)
            records.append(item)
            if preflight:
                continue
            if truth is None:
                truth = outcomes(task)
            y = arr["responses"]
            fixed = y + arr["alpha0"]*(arr["reader"]-y)
            paired = y + arr["alpha1"]*(arr["reader"]-y)
            for donor, result in (("only", y), ("w0", fixed), ("w1", paired)):
                scores = {t: score(prediction, truth) for t, prediction in zip(PATHS, result, strict=True)}
                for t, method in zip(("off", "on"), NATURAL[donor], strict=True):
                    anchor = ref.loc[(task.suite, task.name, task.split, part, method)]
                    if scores[t]["rmse"] != anchor.rmse or scores[t]["r2"] != anchor.r2:
                        raise ValueError(("Regression endpoint difference", key, donor, t))
                for metric in ("rmse", "r2"):
                    rows.append(dict(**common, donor=donor, metric=metric, **{t: scores[t][metric] for t in PATHS}))
            ids = arr["ids"]
            query = ids[ids >= k] - k
            mean, scale = meta["scale"]
            z = (np.concatenate([arr["train_y"], truth])[ids] - mean)/scale
            error = ((fixed[:, query]-truth[query])/scale)**2
            item["obs"] = describe(k, len(truth), arr, z, error, True)
    return rows, records

# ---- Aggregation. Use the same off score denominator throughout each group of interventions
def _effects(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    if metric not in ("acc", "auc", "logloss", "rmse", "r2"):
        raise ValueError("Unknown metric")
    values = frame.loc[:, list(PATHS)]
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Nonfinite natural or intervened score")
    if metric == "rmse" and (values.off <= 0).any():
        raise ValueError("Undefined relative change")
    gain = values.sub(values.off, axis=0)
    if metric == "rmse":
        gain = -100.*gain.div(values.off, axis=0)
    elif metric == "acc":
        gain *= 100.
    elif metric == "logloss":
        gain *= -1.
    for i, tag in enumerate(("a", "v", "r")):
        phi = np.zeros(len(gain))
        for s in range(8):
            if s & (1 << i):
                continue
            n = s.bit_count()
            step = gain[DIRECT[s | (1 << i)]] - gain[DIRECT[s]]
            phi += step.to_numpy() * (factorial(n)*factorial(2-n)/6.)
        gain["phi_"+tag] = phi
        gain["drop_"+tag] = gain.on - gain[DIRECT[7 ^ (1 << i)]]
    if not np.allclose(gain.phi_a+gain.phi_v+gain.phi_r, gain.on, atol=1.e-7, rtol=1.e-7):
        raise ValueError("Order-averaged direct effects do not telescope")
    gain["need_a"] = gain.on - gain.block_a
    gain["need_v"] = gain.on - gain.block_v
    gain["gap_a"] = gain.on - gain.take_a
    gain["gap_v"] = gain.on - gain.take_v
    gain["route_vs_content"] = gain.a - gain.v
    return gain.drop(columns="off")


def fold(draws: pd.DataFrame, real: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require the complete design before any aggregate can be released."""
    if draws.duplicated(TABLE+["split", "trial"]).any() or set(draws.trial) != set(SEEDS):
        raise ValueError("Missing or duplicated trial")
    expected = (13, 100) if real else (38, 200)
    for suite, count, per in zip(("tabarena", "talent"), expected, (30, 1), strict=True):
        group = draws[draws.suite == suite]
        if group.dataset.nunique() != count or not (group.k == (group.n+3)//4).all():
            raise ValueError("Wrong number of tables or budget")
        modes = set(NATURAL) if real else {"60", "only"}
        if set(group.donor) != modes or not (group.groupby(TABLE).size() == per*len(SEEDS)).all():
            raise ValueError("Missing donor or split")
        if not (group.groupby(TABLE+["split"]).trial.nunique() == len(SEEDS)).all():
            raise ValueError("Missing seed")
        expected_rows = count * per * len(SEEDS) * len(modes) * (2 if suite == "tabarena" or real else 1)
        if len(group) != expected_rows:
            raise ValueError("Incomplete metrics")
        if suite == "tabarena" and not real:
            for metric, size in (("auc", 30), ("logloss", 8)):
                if group[group.metric == metric].dataset.nunique() != size:
                    raise ValueError("Different class split")
    numeric = ["n", "k", "q", "views", "c", *PATHS]
    splits = draws.groupby(TABLE+["split"], as_index=False, sort=True)[numeric].mean()
    tables = splits.groupby(TABLE, as_index=False, sort=True)[numeric].mean()
    return splits, tables


@lru_cache(maxsize=40)
def _weights(n: int) -> np.ndarray:
    rng = np.random.default_rng(20527)
    return rng.multinomial(n, np.full(n, 1./n), size=10000).astype(float)/n


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return np.nan
    a, b = rankdata(x), rankdata(y)
    a, b = a-a.mean(), b-b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return a @ b / den if den else np.nan


def _bands(g: pd.DataFrame, gain: pd.DataFrame) -> dict:
    return {"all": np.ones(len(g), bool), "long": g.n.to_numpy() >= 16384, "small": g.n.to_numpy() <= 1500,
            "negative": gain.on.to_numpy() < -1.e-10, "positive": gain.on.to_numpy() > 1.e-10}


def summarize(tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure re-entry, removal and order averages. No arm selection or per-dataset switching."""
    summaries, effects = [], []
    for key, group in tables.groupby(GROUP):
        meta = dict(zip(GROUP, key, strict=True))
        gain = _effects(group, key[-1])
        effects.append(pd.concat([group[TABLE+["n", "k", "q", "views", "c", "off"]], gain], axis=1))
        for band, mask in _bands(group, gain).items():
            unit = gain.loc[mask]
            n = len(unit)
            if not n:
                continue
            data = unit.to_numpy()
            factual = unit.on.to_numpy()
            if band in ("negative", "positive"):
                lo = hi = np.full(data.shape[1], np.nan)
            else:
                lo, hi = np.quantile(_weights(n) @ data, [.025, .975], axis=0)
            for j, name in enumerate(unit):
                a = data[:, j]
                stat = dict(tables=n, gain=a.mean(), median=np.median(a), lo=lo[j], hi=hi[j],
                            wins=(a > 1.e-10).sum(), ties=(np.abs(a) <= 1.e-10).sum(), losses=(a < -1.e-10).sum(),
                            spearman=_rho(a, factual), mae_to_on=np.abs(a-factual).mean(),
                            agree_nonzero=((a*factual > 0.) & (np.minimum(abs(a), abs(factual)) > 1.e-10)).sum(),
                            nonzero=(np.minimum(abs(a), abs(factual)) > 1.e-10).sum())
                summaries.append(dict(**meta, band=band, route=name, **stat))
    return pd.DataFrame(summaries), pd.concat(effects, ignore_index=True)


def stability(draws: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Show separate sampling and official fold variation, without treating them as independent."""
    output = []
    per_seed = draws.groupby(TABLE+["trial"], as_index=False).mean(numeric_only=True)
    arena = splits[splits.suite == "tabarena"].copy()
    arena["repeat"] = arena.split.str.extract(r"^r(\d+)f\d+$")[0]
    if arena["repeat"].nunique() != 10 or arena["repeat"].isna().any():
        raise ValueError("Unexpected repetition names")
    per_rep = arena.groupby(TABLE+["repeat"], as_index=False).mean(numeric_only=True)
    for unit, source in (("trial", per_seed), ("repeat", per_rep), ("split", arena)):
        for key, g in source.groupby([*GROUP, unit]):
            meta = dict(zip(GROUP, key[:-1], strict=True))
            change = _effects(g, key[2])
            output.append(dict(**meta, unit=unit, value=key[-1], tables=len(g), **change.mean().to_dict()))
    return pd.DataFrame(output)

# ---- Actual matching changes. Query targets cannot enter any forward call
def observations(records: list, effects: pd.DataFrame, donor: str) -> dict[str, pd.DataFrame]:
    """Pair layer-level TV and target alignment with prediction gains, including natural losses."""
    index = pd.DataFrame([{k: r[k] for k in KEY} for r in records])
    if index.duplicated().any():
        raise ValueError("Repeated observation")
    rows, obs = [], []
    for r in records:
        rec = r.pop("obs")
        k, q = r["k"], r["q"]
        if rec["keys"] != k or rec["queries"] != min(64, q) or len(rec["positions"]) != min(k, 32)+min(q, 64):
            raise ValueError("Inconsistent attention sampling")
        expected = {name+"_"+m for name in LINKS for m in PREDICTORS}
        if set(rec["association"]) != expected:
            raise ValueError("Missing within-draw association")
        rows.append(rec["layers"])
        obs.append(rec["association"])
    x = np.array(rows, dtype=np.float64)
    if x.shape != (len(records), 2, 12, len(MEASURES)) or not np.isfinite(x).all():
        raise ValueError("Invalid layers")
    pairs = ["suite", "dataset"]
    panel = index.iloc[np.repeat(np.arange(len(index)), 24)].reset_index(drop=True)
    panel["role"] = np.tile(np.repeat(ROLES, 12), len(index))
    panel["layer"] = np.tile(np.arange(1, 13), 2*len(index))
    panel[list(MEASURES)] = x.reshape(-1, len(MEASURES))
    axes = [*pairs, "role", "layer"]
    group = panel.groupby(axes+["split"], as_index=False)[list(MEASURES)].mean()
    layers = group.groupby(axes, as_index=False)[list(MEASURES)].mean()
    assoc = pd.concat([index, pd.DataFrame(obs)], axis=1)
    rho = assoc.groupby([*pairs, "split"], as_index=False).mean(numeric_only=True)
    rho = rho.groupby(pairs, as_index=False).mean(numeric_only=True).drop(columns=["trial"])
    per = layers[layers.role == "query"].groupby(pairs, as_index=False)[list(MEASURES)].mean()
    detail = per.merge(rho, on=pairs, validate="1:1")
    factual = effects[effects.donor == donor][[*TABLE, "n", *ROUTE]]
    matched = factual.merge(detail, on=pairs, validate="m:1")
    if len(matched) != len(factual):
        raise ValueError("Unmatched sampled attention")
    by_layer, by_group = [], []
    for (suite, metric), g in matched.groupby(["suite", "metric"]):
        keep = layers[layers.suite == suite]
        for band, mask in _bands(g, g).items():
            h = g[mask]
            if not len(h):
                continue
            meta = dict(suite=suite, metric=metric, band=band, tables=len(h))
            part = keep[keep.dataset.isin(h.dataset)]
            if len(part) != 24*len(h):
                raise ValueError("Missing layer")
            by_layer.append(part.groupby(["role", "layer"], as_index=False)[list(MEASURES)].mean().assign(**meta))
            for tag in LINKS:
                for measure in PREDICTORS:
                    within = h[tag+"_"+measure].dropna()
                    between = _rho(h[tag].to_numpy(), h[measure].to_numpy())
                    by_group.append(dict(**meta, path=tag, measure=measure, average=h[measure].mean(),
                                         rho_tables=between, rho_queries=within.mean(), valid=len(within)))
    return dict(layers=layers, layer_summary=pd.concat(by_layer, ignore_index=True), attention=matched,
                associations=pd.DataFrame(by_group), per_draw=panel, query_assoc=assoc)


def main() -> None:
    """Save all arms with hashes and controls, or run a label-blind metadata preflight."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", required=True, choices=("classification", "paper", "single"))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--out")
    args = p.parse_args()
    real = args.panel != "classification"
    if real:
        data, records = _regressions(args.panel, args.preflight)
    else:
        data, records = _classes(args.preflight)
    print("verified", args.panel, "draws", len(records), flush=True)
    if args.preflight:
        return
    if len(records) != (1470 if real else 4020) or not args.out.isidentifier():
        raise ValueError("Incomplete observations or invalid folder")
    draws = pd.DataFrame(data)
    splits, tables = fold(draws, real)
    summary, changes = summarize(tables)
    files = observations(records, changes, "w0" if real else "60")
    files.update(draws=draws, splits=splits, tables=tables, receipts=pd.DataFrame(records), summary=summary,
                 effects=changes, stability=stability(draws, splits))
    folder = ROOT / args.out
    folder.mkdir(exist_ok=False)
    for name, df in files.items():
        df.to_csv(folder / (name+".csv"), index=False, float_format="%.17g", lineterminator="\n")
        print(name, len(df))
    extra = ("report_rars_formal_paths.py", "report_rars_union_inputs.py")
    manifest = dict(panel=args.panel, draws=len(records), arms=PATHS, bootstrap_seed=20527, bootstrap=10000,
                    reporter=fingerprint(extra), code=records[0]["code"],
                    artifacts={x.name: file_hash(x) for x in sorted(folder.glob("*.csv"))})
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
