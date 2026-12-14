"""Aggregate direct-access, donor-clamp and sampled attention experiments.

    python scripts/report_rars_routes.py --out report1

Score directions are positive for an improvement. Compare ALREADY FIXED
predictions. No table or target dependent selection takes place here.
"""

from __future__ import annotations

import argparse
import json
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from _rars_lab import RUNS
from _rars_routes import ARMS, DIRECT, MEASURES
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Exactly matched endpoints, including the same fusion coefficient
def _effects(x: dict[str, float]) -> dict[str, float]:
    result = {name: x[name] - x["off"] for name in ARMS}
    for i, label in enumerate(("a", "v", "r")):
        phi = 0.
        for subset in range(8):
            if subset & (1 << i):
                continue
            size = subset.bit_count()
            weight = factorial(size) * factorial(2 - size) / 6
            phi += weight * (x[DIRECT[subset | (1 << i)]] - x[DIRECT[subset]])
        result["phi_" + label] = phi
        result["drop_" + label] = x["on"] - x[DIRECT[7 ^ (1 << i)]]
    for name in ("a", "v"):
        result["need_" + name] = x["on"] - x["block_" + name]
    result["a_v"] = x["av"] - x["a"] - x["v"] + x["off"]
    result["q_k"] = x["a"] - x["q"] - x["k"] + x["off"]
    result["a_gt_v"] = x["a"] - x["v"]
    result["phi_a_gt_v"] = result["phi_a"] - result["phi_v"]
    assert np.isclose(sum(result["phi_" + k] for k in ("a", "v", "r")), result["on"])
    result["query_only"] = result.pop("q")
    result["key_only"] = result.pop("k")
    return result


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return np.nan
    a, b = rankdata(x), rankdata(y)
    a -= a.mean()
    b -= b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 0 else np.nan


def _observe(meta: dict, diagnostic: dict, layers: list) -> dict:
    q = diagnostic["ids"].numpy() >= meta["k"]
    n = int(q.sum())
    assert n == min(meta["q"], 64) and len(q) == n + min(meta["k"], 32)
    data = {key: diagnostic[key].double().numpy() for key in MEASURES}
    assert all(x.shape == (12, len(q)) and np.isfinite(x).all() for x in data.values())
    values = {}
    for group, ids in (("support", ~q), ("query", q)):
        means = {k: a[:, ids].mean(1) for k, a in data.items()}
        for i in range(12):
            layers.append(dict(**meta, role=group, layer=i + 1, **{k: row[i] for k, row in means.items()}))
        values.update({group + "_" + k: x.mean() for k, x in means.items()})
    changes = diagnostic["gain"].numpy()
    assert changes.shape == (len(ARMS), n) and np.isfinite(changes).all()
    for name in ("on", "take_a", "block_a", "a", "v", "r"):
        gain = changes[ARMS.index(name)]
        for key in ("target", "tv", "cosine"):
            values[f"rho_{name}_{key}"] = _corr(data[key][:, q].mean(0), gain)
    return values


def _classifications(prefix: str, family: str, layers: list) -> list:
    draws = []
    for j in range(1, 4):
        folder = RUNS / f"{prefix}{j}"
        seen = set()
        for path in sorted(folder.glob("part_*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                assert "error" not in row and row["id"] not in seen, row.get("dataset")
                seen.add(row["id"])
                series = row["scores"]
                src, = {key.split("/")[0] for key in series if "/" in key}
                data = torch.load(folder / f"{row['id']}.pt", map_location="cpu", weights_only=True)
                meta = {key: row[key] for key in ("suite", "dataset", "n", "q", "k", "c", "holdout", "trial")}
                meta.update(family=family, repeat=j)
                observed = _observe(meta, data, layers)
                for mode in ("only", "60"):
                    for m, metric in enumerate(("acc", "logloss", "auc")):
                        if metric == "auc" and row["c"] != 2:
                            continue
                        x = {name: series[f"{src}/{mode}/{name}"][m] for name in ARMS}
                        if any(z is None for z in x.values()):
                            continue
                        signed = (100., -1., 1.)[m]
                        effects = _effects({a: signed * y for a, y in x.items()})
                        draws.append(dict(**meta, mode=mode, metric=metric, baseline=x["off"], score=x["on"],
                                          **effects, **observed))
        assert seen == set(range(238)), (prefix, j, sorted(set(range(238)) - seen))
    return draws


def _regressions(layers: list, key: str) -> list:
    draws = []
    for task, trial in schedule(["internal"]):
        path = result_path(ROOT / key, task, trial)
        result = torch.load(path, map_location="cpu", weights_only=True)
        meta = result["meta"]
        meta.update(family="regression", c=0, repeat=(17, 71, 209).index(trial) + 1)
        observed = _observe(meta, result["diagnostic"], layers)
        for mode in ("only", "off", "on", "adaptive"):
            for metric in ("rmse", "r2"):
                x = {a: result["scores"][mode + "/" + a][metric] for a in ARMS}
                signed = -100. / max(x["off"], 1.e-12) if metric == "rmse" else 1.
                effects = _effects({a: signed * y for a, y in x.items()})
                draws.append(dict(**meta, mode=mode, metric=metric, baseline=x["off"], score=x["on"],
                                  **effects, **observed))
    return draws


# ---- All intervals resample tables, never treating folds or seeds as independent
EFFECTS = list(_effects(dict.fromkeys(ARMS, 0.)))
KEYS = ["family", "suite", "mode", "metric"]
BASIC = ["on", "a", "v", "r", "phi_a", "phi_v", "phi_r", "take_a", "block_a"]


def _groups(df: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    pieces = [("all", df), ("long", df[df.n >= 16384]), ("short", df[df.n < 16384])]
    if df.c.min() > 0:
        pieces += [("binary", df[df.c == 2]), ("multi", df[df.c > 2]), ("coded", df[df.c > 10])]
    return [(tag, rows) for tag, rows in pieces if len(rows)]


def _intervals(summary: list, metadata: dict, group: pd.DataFrame, names: list[str]) -> None:
    x = group[names].to_numpy()
    assert np.isfinite(x).all()
    rng = np.random.default_rng(1391)
    # Count-vector bootstrap, exactly paired across the interventions.
    p = np.full(len(group), 1. / len(group))
    w = rng.multinomial(len(group), p, size=10000)
    lo, hi = np.quantile(w @ x / len(group), [.025, .975], axis=0)
    for j, name in enumerate(names):
        d = x[:, j]
        wins, losses = (d > 1.e-10).sum(), (d < -1.e-10).sum()
        summary.append(dict(**metadata, effect=name, tables=len(group), delta=d.mean(), low=lo[j], high=hi[j],
                            median=np.median(d), wins=wins, ties=len(group)-wins-losses, losses=losses))


def _main_group(info: dict) -> bool:
    return info["mode"] in ("60", "off") and (info["metric"] != "auc" or info["band"] == "binary")


def report(df: pd.DataFrame, out: Path) -> None:
    """Tabulate gain per table and trial, Shapley values and descriptive diagnostics."""
    df.to_csv(out / "draws.csv", index=False)
    item = df.groupby(KEYS + ["dataset"], as_index=False, sort=True).mean(numeric_only=True)
    item.to_csv(out / "tables.csv", index=False)
    observations = [key for key in df if key.startswith(("query_", "support_", "rho_"))]
    summary, stability, association = [], [], []
    for key, group in item.groupby(KEYS):
        for band, panel in _groups(group):
            info = dict(zip(KEYS, key), band=band)
            names = EFFECTS if _main_group(info) else BASIC
            _intervals(summary, info, panel, names)
            if not _main_group(info):
                continue
            for side, data in (("all", panel), ("positive", panel[panel.on > 1.e-10]),
                               ("negative", panel[panel.on < -1.e-10])):
                if not len(data):
                    continue
                means = data[observations+BASIC].mean().to_dict()
                rho = {f"between_{a}_{b}": _corr(data[a].to_numpy(), data["query_" + b].to_numpy())
                       for b in ("target", "tv", "cosine") for a in ("on", "take_a", "phi_a")}
                association.append(dict(**info, side=side, tables=len(data), **means, **rho))
    for key, group in df.groupby(KEYS + ["repeat"]):
        for band, panel in _groups(group):
            info = dict(zip(KEYS + ["repeat"], key), band=band, tables=len(panel))
            stability.append(dict(**info, **panel[EFFECTS].mean().to_dict()))
    for name, records in (("summary", summary), ("stability", stability), ("association", association)):
        pd.DataFrame(records).to_csv(out / (name + ".csv"), index=False)


def main() -> None:
    """Report complete runs. Each family is paired only to its own baseline."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--classify", nargs="*", default=["routes", "routesb", "routef", "routefb"])
    p.add_argument("--reg", choices=("reg_routes", "reg_uroutes"), default="reg_routes")
    p.add_argument("--skip-reg", action="store_true")
    args = p.parse_args()
    if not args.out.isidentifier():
        raise ValueError(args.out)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    layers = []
    records = [] if args.skip_reg else _regressions(layers, args.reg)
    for prefix in args.classify:
        records.extend(_classifications(prefix, prefix, layers))
    frame = pd.DataFrame(layers)
    frame.to_csv(out / "layers.csv", index=False)
    frame.groupby(["family", "suite", "role", "layer"], as_index=False)[list(MEASURES)].mean().to_csv(
        out / "profile.csv", index=False)
    print(pd.DataFrame(records).groupby(["family", "suite"])["dataset"].nunique(), flush=True)
    report(pd.DataFrame(records), out)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
