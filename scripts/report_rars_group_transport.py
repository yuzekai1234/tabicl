"""Report attention mass/conditional exchange. A800, internal development only.

    python scripts/report_rars_group_transport.py --out uj_gtra
    python scripts/report_rars_group_transport.py --out uj_gtra_repeat --repeat

All grouping effects use the corresponding reconstructed endpoint. RMSE
attributions use a common off-state denominator after averaging the trials.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from _rars_group_transport import ANCHORS, DIAGNOSTICS, MODES
from _rars_lab import RUNS
from _rars_reg_data import file_hash
from _rars_reg_run import fingerprint
from report_rars_cascade import SPLIT, SRC, TRIAL, _classroom
from report_rars_routes import _corr, _groups, _intervals
from report_rars_signal_trials import META
from study_rars_reg_bank import ROOT, result_path, schedule

KEYS = ["family", "protocol", "suite", "mode", "metric"]
ORIG = {"off": "off", "old": "on", "take": "take_a", "block": "block_a"}
TRACE = [a+"_"+b for a in ("support", "query") for b in (*DIAGNOSTICS, "mass")]
RECORD = ("suite", "dataset", "trial", "n", "q", "k")


# ---- Unchanged support membership, native trajectories and three task keys
def _observe(meta: dict, data: dict, layers: list, receipts: list) -> dict:
    k = meta["k"]
    if k != (meta["n"]+3)//4 or data["ids"].shape != (k,) or data["ids"].unique().numel() != k:
        raise ValueError("Unexpected support size or repeated training row")
    first, *rest = data["views"]
    sizes = first["sizes"]
    if int(sizes.sum()) != k or (sizes < 1).any() or any(not torch.equal(d["sizes"], sizes) for d in rest):
        raise ValueError("Invalid partition")
    dists = torch.stack([d["trace"] for d in data["views"]]).mean(0)
    mass = torch.stack([d["mass"] for d in data["views"]]).mean(0)
    errors = torch.stack([d["errors"] for d in data["views"]]).amax(0)
    if (dists.shape != (12, 2, 6) or mass.shape != (12, 2) or errors.shape != (2, 4)
            or not all(d.isfinite().all() for d in (dists, mass, errors))):
        raise ValueError("Trace size or finiteness failure")
    if (dists[..., [0]]+1.e-8 < dists[..., [2, 4]]).any() or (dists[..., [1]]+1.e-8 < dists[..., [3, 5]]).any():
        raise ValueError("Invalid coarse distance")
    receipt = {g+"_"+key: float(errors[j, i]) for j, g in enumerate("tr") for i, key in enumerate(ANCHORS)}
    receipts.append(dict(**meta, key=data["key"], seed=data["seed"], groups=len(sizes), views=len(data["views"]),
                         smallest=int(sizes.min()), largest=int(sizes.max()), **receipt))
    measures = {}
    for i, role in enumerate(("support", "query")):
        arrays = {name: dists[:, i, j].numpy() for j, name in enumerate(DIAGNOSTICS)}
        arrays["mass"] = mass[:, i].numpy()
        measures.update({role+"_"+key: x.mean() for key, x in arrays.items()})
        for j in range(12):
            layers.append(dict(**meta, role=role, layer=j+1, **{a: x[j] for a, x in arrays.items()}))
    return measures


def _classification(times: int, layers: list, receipts: list) -> list:
    items = []
    for i in range(times):
        suffix = ("b" if i >= 3 else "") + str(i % 3+1)
        group = "qgtra"+suffix
        bases = _classroom("uroute"+suffix)
        for j, row in _classroom(group).items():
            data = torch.load(RUNS / group / f"{j}.pt", map_location="cpu", weights_only=True)
            old = bases[j]
            if (not all(row[h] == old[h] for h in META) or (row["trial"], row["holdout"]) != (TRIAL[i], SPLIT[i])
                    or not all(row[h] == data[h] for h in ("trial", "seed", "key"))):
                raise ValueError(("Changed pairing", group, j))
            meta = dict(family="classification", protocol="internal", repeat=i+1, c=row["c"],
                        **{key: row[key] for key in RECORD})
            measures = _observe(meta, data, layers, receipts)
            for mode in ("60", "only"):
                prefix = f"{SRC}/{mode}/"
                if any(row["scores"][prefix+a] != old["scores"][prefix+b] for a, b in ORIG.items()):
                    raise ValueError(("Changed canonical scores", group, j, mode))
                for z, metric in enumerate(("acc", "logloss", "auc")):
                    if z == 2 and meta["c"] != 2:
                        continue
                    scores = {name: row["scores"][prefix+name][z] for name in MODES}
                    items.append(dict(**meta, mode=mode, metric=metric, **scores, **measures))
    return items


def _real(repeat: bool, layers: list, receipts: list) -> list:
    items = []
    tags = {"rgtra1": "single"}
    if repeat:
        tags["rgtra2"] = "paper"
    for task, trial in schedule(["internal"]):
        prior = torch.load(result_path(ROOT / "reg_uroutes", task, trial), weights_only=True, map_location="cpu")
        paired = None
        for label, protocol in tags.items():
            data = torch.load(result_path(ROOT / label, task, trial), map_location="cpu", weights_only=True)
            meta = {key: data[key] for key in RECORD}
            if (data["protocol"] != protocol or not all(prior["meta"][k] == v for k, v in meta.items())
                    or trial != data["trial"] or task.name != data["dataset"]):
                raise ValueError("Different regression split")
            if paired is not None and (not torch.equal(paired["ids"], data["ids"])
                                       or paired["key"] != data["key"] or paired["seed"] != data["seed"]):
                raise ValueError("Regression views changed the context")
            paired = data
            meta.update(family="regression", protocol=protocol, repeat=TRIAL.index(trial)+1, c=0)
            measures = _observe(meta, data, layers, receipts)
            for mode in ("off", "old", "only", "adaptive"):
                lookup = "on" if mode == "old" else mode
                records = {name: data["scores"][mode+"/"+name] for name in MODES}
                if protocol == "single" and any(records[a] != prior["scores"][lookup+"/"+b] for a, b in ORIG.items()):
                    raise ValueError(("Changed regression counterparts", task.name, trial, mode))
                for metric in ("rmse", "r2"):
                    items.append(dict(**meta, mode=mode, metric=metric, **measures,
                                      **{name: row[metric] for name, row in records.items()}))
    return items

# ---- Common denominator and full paired factorial within each reconstructed path
def effects(scores: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Use one off denominator per table, even when measuring ordered marginal effects."""
    s = scores.metric.map(dict(acc=100., logloss=-1., auc=1., r2=1., rmse=-100.))
    scale = s.where(scores.metric != "rmse", -100./scores.off.clip(lower=1.e-12))
    if not np.isfinite(scale).all():
        raise ValueError("Unknown metric")
    panel = scores.drop(columns=list(MODES)).copy()
    panel["baseline"] = scores.off
    panel["score"] = scores.old
    delta = scores[list(MODES)].sub(scores.off, axis=0).mul(scale, axis=0)
    out = {k: delta[k] for k in ORIG if k != "off"}
    for g in "tr":
        for code, label in ANCHORS.items():
            error = delta[g+code] - delta[label]
            out[g+"_err"+code] = error
            out[g+"_mae"+code] = error.abs()
        for init in "01":
            p = g+init
            zz, a, b, c = [delta[p+code] for code in ("00", "10", "01", "11")]
            part = dict(between_first=a-zz, within_first=b-zz, between_last=c-b, within_last=c-a,
                        between=((a-zz)+(c-b))*.5, within=((b-zz)+(c-a))*.5, total=c-zz,
                        interaction=c-b-a+zz, preference=a-b)
            np.testing.assert_allclose(part["between"]+part["within"], c-zz, atol=1.e-10)
            out.update({p+"_"+key: gain for key, gain in part.items()})
    for init in "01":
        for tag in ("between", "within", "between_first", "within_first", "total"):
            suffix = init+"_"+tag
            out["excess"+suffix] = out["t"+suffix]-out["r"+suffix]
    tail = pd.DataFrame(out)
    if not np.isfinite(tail.to_numpy()).all():
        raise ValueError("Missing or nonfinite contrasts")
    return pd.concat([panel, tail], axis=1), list(out)


def _bands(frame: pd.DataFrame, key: dict, stratified: bool) -> list[tuple[str, pd.DataFrame]]:
    core = key["mode"] in ("60", "off")
    parts = _groups(frame) if core else [("all", frame)]
    if key["family"] == "classification" and key["metric"] == "auc":
        parts = [(a, b) for a, b in parts if a != "binary"]
    if core and stratified:
        for label, z in (("positive", frame.old > 1.e-10), ("negative", frame.old < -1.e-10)):
            if z.any():
                parts.append((label, frame[z]))
    return parts


def _summaries(arms: pd.DataFrame, names: list, period: str) -> dict:
    stats, diagnostic = [], []
    for key, group in arms.groupby(KEYS):
        info = dict(zip(KEYS, key), period=period)
        for band, piece in _bands(group, info, True):
            meta = dict(info, band=band)
            _intervals(stats, meta, piece, names+TRACE)
            if info["mode"] not in ("60", "off"):
                continue
            for name in ("old", "take", "t0_between", "t0_within", "t0_total", "excess0_between",
                         "t1_between", "t1_within", "r0_between", "r0_within"):
                x = piece[name].to_numpy()
                y = piece.old.to_numpy()
                stats_r = {"rho_"+h: _corr(x, piece[h].to_numpy()) for h in TRACE}
                ok = np.abs(y) > 1.e-10
                diagnostic.append(dict(**meta, effect=name, tables=len(piece), gain=x.mean(), natural=y.mean(),
                                       rho=_corr(x, y), mae=np.abs(x-y).mean(), active=ok.sum(),
                                       same=(((x > 1.e-10) & (y > 1.e-10)) | ((x < -1.e-10) & (y < -1.e-10))).sum(),
                                       worst=piece.dataset.iloc[y.argmin()], worst_gain=x[y.argmin()],
                                       worst_natural=y.min(), **stats_r))
    return dict(summary=pd.DataFrame(stats), association=pd.DataFrame(diagnostic))


def _report(raw: pd.DataFrame, times: int) -> dict:
    counts = raw.groupby(KEYS+["dataset"]).size()
    if ((counts.loc["classification"] != times).any() or (counts.loc["regression"] != 3).any()
            or raw.duplicated(KEYS+["dataset", "repeat"]).any()):
        raise ValueError("Incorrect trial counts")
    panels = {"all": raw}
    if times == 6:
        cl = raw[raw.family == "classification"]
        panels.update(first=cl[cl.repeat <= 3], repeat=cl[cl.repeat > 3])
    result = {}
    for period, subset in panels.items():
        grouped = subset.drop(columns=["trial", "repeat"]).groupby(KEYS+["dataset"], as_index=False).mean()
        table, names = effects(grouped)
        frames = _summaries(table, names, period)
        frames["tables"] = table.assign(period=period)
        for key, df in frames.items():
            result.setdefault(key, []).append(df)
    frames = {key: pd.concat(value, ignore_index=True) for key, value in result.items()}
    draws, names = effects(raw)
    records = []
    for key, group in draws.groupby(KEYS+["repeat"]):
        info = dict(zip(KEYS+["repeat"], key))
        for band, piece in _bands(group, info, False):
            records.append(dict(**info, band=band, tables=len(piece), **piece[names+TRACE].mean().to_dict()))
    frames.update(stability=pd.DataFrame(records), draws=draws)
    return frames


# ---- Validate all historical anchors before creating an immutable result directory
def main() -> None:
    """Compute absolute scores, paired estimates, stability, association and numerical fidelity."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeat", action="store_true")
    args = parser.parse_args()
    if not args.out.isidentifier():
        raise ValueError("Unsafe destination name")
    torch.set_num_threads(1)
    times = 6 if args.repeat else 3
    layers, receipts = [], []
    categorical = _classification(times, layers, receipts)
    print("classification", len(receipts), flush=True)
    continuous = _real(args.repeat, layers, receipts)
    expected = 238*times+66*(6 if args.repeat else 3)
    if len(receipts) != expected or len(layers) != expected*24:
        raise ValueError("Missing trajectories")
    print("verified", len(receipts), flush=True)
    raw = pd.DataFrame(categorical+continuous)
    if not np.isfinite(raw[[*MODES, *TRACE]].to_numpy()).all():
        raise ValueError("Incomplete scores or layers")
    frames = _report(raw, times)
    layer_frame = pd.DataFrame(layers)
    keys = ["family", "protocol", "suite", "role", "layer"]
    frames.update(receipts=pd.DataFrame(receipts), scores=raw, layers=layer_frame,
                  geometry=layer_frame.groupby(keys, as_index=False)[[*DIAGNOSTICS, "mass"]].mean())
    files = ("_rars_group_transport.py", "study_rars_group_transport.py", "study_rars_reg_group_transport.py",
             "report_rars_group_transport.py", "report_rars_cascade.py", "report_rars_routes.py")
    out = ROOT / args.out
    out.mkdir(exist_ok=False)
    for name, frame in frames.items():
        frame.to_csv(out / (name+".csv"), index=False, lineterminator="\n", float_format="%.17g")
    report = dict(count=len(receipts), worker=fingerprint(files), modes=MODES, anchors=ANCHORS, verify=True,
                  files={p.name: file_hash(p) for p in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    print("done", len(frames["summary"]), "effects")


if __name__ == "__main__":
    main()
