"""Audit the promoted local smoothing trajectories, then compare on complete evaluation panels.

    python scripts/report_rars_near_check.py --panel check

Both view protocols, all sampling trials and all tasks must be present before
the scorer sees a single outcome array. Reconstruct each common weight and
the exact four endpoint predictions from the stored diagnostic arrays.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json

import numpy as np
import pandas as pd
import torch

import _rars_rei_recipe as recipe
from _rars_reg_data import CHECKSUM, SEEDS, Task, file_hash, inputs, outcomes, score, tasks
from _rars_reg_run import destination, fingerprint, read_result
from predict_rars_continuous import digest
from report_rars_reg_union import _paired
from report_rars_regression import LONG, STAGES, _gmean, _ratio, _wins
from study_rars_reg_bank import PANELS, recover, result_path
from study_rars_near_check import BASE, FOLDER, OUT, PRIMARY, PROTOCOLS, SOURCES, _measured, modes
from _rars_reg_reader import _weights
from study_rars_reg_union import history


# ---- Audit and independent signed prediction recombination
def contrasts(labels: tuple[str, ...]) -> list[tuple]:
    """Pairs are ordered from reference to treatment."""
    pairs = [("late", "fixed"), ("matched", "proposed"), ("late", "proposed"), ("full", "proposed")]
    for label in labels:
        prefix = label+"_"
        pairs.extend([(ctrl, prefix+ctrl) for ctrl in BASE[1:]])
        pairs.extend([(prefix+"late", prefix+"fixed"), (prefix+"matched", prefix+"proposed"),
                      (prefix+"late", prefix+"proposed"), ("full", prefix+"proposed"), ("previous", prefix+"proposed"),
                      ("subset", prefix+"write")])
        pairs.extend([("fixed", prefix+"old_input"), ("fixed", prefix+"old_output"),
                      (prefix+"old_input", prefix+"fixed"), (prefix+"old_output", prefix+"fixed")])
    return pairs


@torch.no_grad()
def _audit(task: Task, labels: tuple[str, ...], code: str) -> list[dict]:
    table, key = inputs(task)
    records = []
    for trial in SEEDS:
        ids, old, basis, coeff = recover(table, key, task, trial)
        cache = result_path(OUT / "observations", task, trial)
        z = torch.load(cache, weights_only=True, map_location="cpu")
        if (z["key"] != key or z["trial"] != trial or z["code"] != code or z["labels"] != labels
                or not np.array_equal(ids, z["ids"].numpy()) or len(ids) != (len(table.y)+3)//4
                or z["original"] != digest(ids, old.order, old.scores, old.refit, old.disagreement)
                or z["before"] != 22 or not np.array_equal(z["y"].numpy(), table.y[ids])):
            raise ValueError("Unknown evidence or sampling")
        reads = {PRIMARY: _measured(z, old, basis, coeff)}
        y = z["y"].to(basis.device)
        design = torch.cat((basis, z["extra"].to(basis.device)[:, None]), 1)
        one, two = old.order.tensor_split(2)
        for fit, recv in ((two, one), (one, two), (slice(len(y)), slice(len(y), None))):
            w = _weights(design[fit], y[fit])
            if not torch.equal(design[recv] @ w, reads[PRIMARY].scores[recv]):
                raise ValueError("Support calibration changed")
        receipt = file_hash(cache)
        for protocol in PROTOCOLS:
            path = destination(OUT, task, protocol, str(trial))
            archive = destination(FOLDER, task, protocol, str(trial))
            meta, pred = read_result(path)
            ref, prior = read_result(archive)
            full_path = history(task, protocol, "reference")
            full, _ = read_result(full_path)
            if (key != full["data_sha"] or key != meta["data_sha"] or key != ref["data_sha"]
                    or meta["old_sha"] != file_hash(archive) or meta["code_sha"] != code or meta["part"] != str(trial)
                    or meta["checkpoint"] != CHECKSUM or meta["protocol"] != protocol or tuple(meta["labels"]) != labels
                    or prior.features != pred.features or not np.array_equal(ids, pred.ids)
                    or not np.array_equal(ids, prior.ids) or meta["seed"] != ref["seed"]):
                raise ValueError("Different reference task or views")
            for label, read in reads.items():
                p = label+"_"
                info = pred.diagnostics[label]
                f = read.refit
                np.testing.assert_array_equal(f, pred.means[p+"reader"])
                native = prior.means["subset"]
                changed = pred.means[p+"write"]
                if info["input"] != digest(read.scores) or info["ordered"] != digest(ids, old.order):
                    raise ValueError("Different reader input")
                w0 = recipe.weight(np.asarray(prior.diagnostics["widths0"]), read)
                w1 = recipe.weight(np.asarray(info["sd"]), read)
                if info["w0"] != digest(w0) or info["w1"] != digest(w1) or not np.all((w0 >= 0.) & (w0 <= 1.)):
                    raise ValueError("Different alpha source")
                for arm, x, w in (("late", native, w0), ("fixed", changed, w0),
                                  ("matched", native, w1), ("proposed", changed, w1)):
                    value = x+w*(f-x)
                    np.testing.assert_array_equal(pred.means[p+arm], value)
                    if meta["scores_sha"][p+arm] != digest(value):
                        raise ValueError("Prediction SHA mismatch")
                w_old = recipe.weight(np.asarray(prior.diagnostics["widths0"]), old)
                pair = ((prior.means["write"], w0, f, "old_input"), (changed, w_old, old.refit, "old_output"))
                for v, w, forecast, tag in pair:
                    check = v+w*(forecast-v)
                    np.testing.assert_array_equal(check, pred.means[p+tag])
                for tag, value in pred.means.items():
                    if digest(value) != meta["scores_sha"][tag]:
                        raise ValueError("Corrupt receipt")
                work = Counter(old.costs["omitted"])
                costs = z["costs"]
                for stage in (costs["calibration"], *costs["omitted"].values()):
                    work.update(stage)
                partial = work["matmul"]
                for stage in (z["refit"], costs["predict"], *costs["all"].values()):
                    work.update(stage)
                shared = sum(costs[g][s].get("matmul", 0) for g in ("omitted", "all")
                             for s in ("metric", "design", "transform"))
                if work != info["reader"]:
                    raise ValueError("Cost replay failed")
                for arm in BASE[1:]:
                    bill = dict(prior.bills[arm], reader=partial if arm == "write" else work["matmul"])
                    if bill != pred.bills[p+arm]:
                        raise ValueError(("Changed matrix bill", arm))
                records.append(dict(suite=task.suite, name=task.name, split=task.split, trial=trial, protocol=protocol,
                                    mode=label, bank=receipt, archive=meta["old_sha"], output=file_hash(path),
                                    reference=file_hash(full_path), n=len(table.y), k=len(ids), q=len(native),
                                    shared=shared, near_weight=read.weights[PRIMARY], risk=read.risk, w0=info["w0"],
                                    w1=info["w1"], alpha0=info["a0"], alpha1=info["a1"], input_sha=info["input"],
                                    **{k: work[k] for k in ("solve", "extra_nodes", "boost_hist_proxy",
                                                           "extra_feature_proxy", "boost_read_proxy", "matmul", "eigen",
                                                           "triangular", "eig_est")}))
    return records



# ---- Outcomes are loaded only after the entire archive has passed the audit
KEYS = ["suite", "protocol", "name"]
METRICS = ["rmse", "mae", "r2", "n", "k", "q", "views", "matrix", *STAGES]


def _scores(jobs: list[Task], registry: pd.DataFrame) -> pd.DataFrame:
    rows = []
    lookup = registry.drop_duplicates(KEYS+["split", "trial"]).set_index(KEYS+["split", "trial"])
    for task in jobs:
        y = outcomes(task)
        for protocol in PROTOCOLS:
            for part in ("reference", *SEEDS):
                first = part == "reference"
                mask = lookup.loc[(task.suite, protocol, task.name, task.split, SEEDS[0] if first else part)]
                if first:
                    data = [(history(task, protocol, "reference"), mask.reference, ("full",))]
                else:
                    data = [(destination(FOLDER, task, protocol, str(part)), mask.archive, (*BASE, "previous")),
                            (destination(OUT, task, protocol, str(part)), mask.output, ())]
                for path, verified, keep in data:
                    if file_hash(path) != verified:
                        raise ValueError("Changed archive after audit")
                    meta, pred = read_result(path)
                    for name in keep or tuple(pred.means):
                        bill = pred.bills[name]
                        if set(bill)-set(STAGES):
                            raise ValueError("Unexpected matrix operation")
                        rows.append(dict(suite=task.suite, name=task.name, split=task.split, protocol=protocol,
                                         trial=str(part), method=name, n=meta["n"], k=meta["k"], q=meta["q"],
                                         views=meta["views"], matrix=sum(bill.values()), **score(pred.means[name], y),
                                         **{col: bill.get(col, 0) for col in STAGES}))
    raw = pd.DataFrame(rows)
    if raw.duplicated(KEYS+["split", "method", "trial"]).any():
        raise ValueError("Repeated trial")
    return raw


def _tables(raw: pd.DataFrame) -> pd.DataFrame:
    folds = raw.groupby(KEYS+["split", "method"])
    counts = folds.size().reset_index(name="count")
    if not counts["count"].eq(np.where(counts.method == "full", 1, 3)).all():
        raise ValueError("Incorrect trial count")
    group = folds[METRICS].mean().reset_index().groupby(KEYS+["method"])
    data = group[METRICS].mean()
    data["folds"] = group.size()
    data = data.reset_index()
    if not data.folds.eq(np.where(data.suite == "tabarena", 30, 1)).all():
        raise ValueError("Missing split")
    data["long"] = data.n >= LONG
    data["exposure"] = "external"
    if (data.suite == "talent").any():
        from _rars_reg_data import CHECK, TUNE

        data.loc[data.suite == "talent", "exposure"] = "untouched"
        for group_name, names in (("check", CHECK), ("tune", TUNE)):
            data.loc[(data.suite == "talent") & data.name.isin(names), "exposure"] = group_name
    full = data[data.method == "full"][KEYS+["rmse", "matrix"]].rename(
        columns={"rmse": "full_rmse", "matrix": "full_matrix"})
    result = data.merge(full, on=KEYS, validate="m:1")
    result["ratio"] = _ratio(result.rmse.to_numpy(), result.full_rmse.to_numpy())
    return result


def _summary(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (suite, protocol, arm), group in data.groupby(["suite", "protocol", "method"]):
        before, after = group.full_rmse.to_numpy(), group.rmse.to_numpy()
        w, t, l = _wins(after, before)
        rows.append(dict(suite=suite, protocol=protocol, method=arm, tables=len(group), splits=int(group.folds.sum()),
                         median_ratio=group.ratio.median(), geomean=_gmean(group.ratio.to_numpy()), r2=group.r2.mean(),
                         wins=w, ties=t, losses=l, saving=100.*(1.-group.matrix.sum()/group.full_matrix.sum()),
                         total=group.matrix.sum(), full=group.full_matrix.sum(),
                         **{k: group[k].sum() for k in STAGES}))
    return pd.DataFrame(rows)


def _seeds(data: pd.DataFrame, pairs: list[tuple], facet: str) -> pd.DataFrame:
    ids = KEYS+["split", "trial"]
    other = data[data.method != "full"]
    if facet == "split":
        other = other[other.suite == "tabarena"]
    if not len(other):
        return pd.DataFrame()
    frame = other.pivot(index=ids, columns="method", values="rmse").reset_index()
    rows = []
    for (suite, protocol, part), group in frame.groupby(["suite", "protocol", facet]):
        table = group.drop(columns=["trial", "split"]).groupby("name").mean(numeric_only=True)
        for ctrl, arm in pairs:
            if ctrl == "full":
                continue
            a, b = table[ctrl].to_numpy(), table[arm].to_numpy()
            w, t, l = _wins(b, a)
            gain = 100.*(1.-_ratio(b, a))
            rows.append(dict(suite=suite, protocol=protocol, facet=facet, part=part, control=ctrl, method=arm,
                             tables=len(a), gain=gain.mean(), median=np.median(gain), wins=w, ties=t, losses=l))
    return pd.DataFrame(rows)


def advance(paired: pd.DataFrame) -> bool:
    """Apply the predeclared rule to the one primary readout, never switch candidates."""
    candidate = PRIMARY+"_proposed"
    lookup = paired[paired.scope == "all"].set_index(["protocol", "control", "method"])
    key = ("paper", "proposed", candidate)
    if key not in lookup.index:
        return False
    both = lookup.loc[key, :]
    single = lookup.loc[("single", "proposed", candidate), :]
    fixed = lookup.loc[("paper", PRIMARY+"_late", PRIMARY+"_fixed"), :]
    return bool(both.rmse_pct_delta > 0. and both.r2_delta >= 0. and both.wins > both.losses
                and both.rmse_pct_loo_low > 0. and fixed.rmse_pct_delta > 0. and single.rmse_pct_delta > 0.)


# ---- All generated files belong to this supplementary run
def main() -> None:
    """Require all records before reporting either protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("check", "formal"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    labels = modes(args.panel)
    worker = fingerprint(SOURCES)
    jobs = [task for suite in PANELS[args.panel] for task in tasks(suite)]
    if len(jobs) != (20 if args.panel == "check" else 490):
        raise ValueError("Unexpected panel size")
    registry = pd.DataFrame([row for task in jobs for row in _audit(task, labels, worker)])
    if len(registry) != len(jobs)*6*len(labels):
        raise ValueError("Missing audit receipts")
    print("verified", len(registry), flush=True)
    raw = _scores(jobs, registry)
    table = _tables(raw)
    pairs = contrasts(labels)
    paired = _paired(table, pairs)
    stability = pd.concat([_seeds(raw, pairs, s) for s in ("split", "trial")], ignore_index=True)
    frames = dict(summary=_summary(table), paired=paired, tables=table, stability=stability,
                  receipts=registry, trials=raw)
    gate = advance(paired) if args.panel == "check" else False
    out = OUT / (args.panel+"_report")
    out.mkdir(exist_ok=False)
    for key, frame in frames.items():
        frame.to_csv(out / (key+".csv"), index=False, lineterminator="\n", float_format="%.17g")
    manifest = dict(panel=args.panel, worker=worker, reporter=fingerprint(("report_rars_near_check.py",)),
                    primary=PRIMARY, labels=labels, advance=gate, records=len(raw), verified=len(registry),
                    artifacts={p.name: file_hash(p) for p in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    print(manifest)


if __name__ == "__main__":
    main()
