"""Independent global-weight comparison of the strict input interventions.

    python scripts/report_rars_column_formal.py --validation uj_grid --preflight
    python scripts/report_rars_column_formal.py --validation uj_grid --out uj_grid_final

Compare to the original injected predictor at .60 without changing it.
Choosing the coefficient by the official grid is a diagnostic limit only.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_column_mix import GRID, INPUTS, METHODS
from _rars_reg_data import file_hash
from _rars_reg_run import fingerprint as code_hash
from _rars_value_ledger import METRICS, SEEDS, _values
from report_rars_union_inputs import _read
from study_rars_column_formal import FILES, MATCH, OUT, PARENT, PRIMARY, ROOT, TAGS, validation
from study_rars_value import fingerprint


# ---- Validate the off/on decoder, the .60 references and the grid of raw predictions
def _records(preflight: bool, identity: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref = _read(PRIMARY / "report" / "draws.csv").set_index(["idx", "trial"], verify_integrity=True)
    if len(ref) != 4020:
        raise ValueError("Primary draw count")
    code = code_hash(FILES)
    rows, audit = [], []
    for i in range(1340):
        path = OUT / f"{i}.json"
        if preflight and not path.exists():
            continue
        record = json.loads(path.read_text())
        data = OUT / f"{i}.pt"
        previous = PARENT / path.name
        base = json.loads(previous.read_text())
        if (base["main_sha"] != file_hash(PRIMARY / path.name) or record["parent_sha"] != file_hash(previous)
                or record["prediction_sha"] != file_hash(data) or record["code_sha"] != code
                or record["meta"] != base["meta"] or record["meta"]["idx"] != i or record["weights_sha"] != identity):
            raise ValueError(("Input or validation identity", i))
        raw = torch.load(data, weights_only=True, map_location="cpu")
        for key in ("meta", "parent_sha", "weights_sha", "code_sha"):
            if raw[key] != record[key]:
                raise ValueError(("Input manifest mismatch", i, key))
        for t, block, orig, sealed in zip(SEEDS, record["rows"], base["rows"], raw["rows"], strict=True):
            src = ref.loc[(i, str(t))]
            if (block["trial"] != t or block["k"] != (src.n+3)//4 or block["code"] != fingerprint(*sealed["maps"])
                    or block["output"] != fingerprint(sealed["direct"]) or block["field"] != src.evidence_hash
                    or block["output"] != src.direct_score_hash or any(block[key] != orig[key] for key in TAGS)
                    or any(block[key] != src[key] for key in TAGS if key != "trial")
                    or set(block["metrics"]) != set(METHODS) or set(block["hashes"]) != set(METHODS)
                    or len(sealed["maps"]) != 1+int(src.c > 10)):
                raise ValueError(("Context or shallow drift", i, t))
            if (set(block["neural_inputs"]) != set(INPUTS) or block["neural_inputs"]["native"] != src.neural
                    or any(block["neural_inputs"][x] != orig["neural_inputs"][x] for x in INPUTS[1:])
                    or set(block["writes"]) != set(INPUTS)
                    or any(v != src.proposed_flops-src.late_flops for v in block["writes"].values())):
                raise ValueError(("Work mismatch", i, t))
            trace = [(key, j) for key, j, _, _ in block["trace"]]
            if trace != [(x, j) for j in range(len(sealed["maps"])) for x in INPUTS]:
                raise ValueError("Incomplete view log")
            item = dict(suite=src.suite, name=src.dataset, idx=i, split=src.split, trial=t, n=src.n,
                        q=src.q, k=src.k, classes=int(src.c), full=src.full_flops)
            audit.append(dict(**item, seed=src.seed, support=src.assigned, folds=src.folds, evidence=block["field"],
                              code=block["code"], validation=identity, logits=record["prediction_sha"],
                              report=record["parent_sha"], output=block["output"]))
            for method in METHODS:
                hashes, metrics = block["hashes"][method], block["metrics"][method]
                if (set(hashes) != {str(w) for w in GRID} or hashes["100"] != block["output"]
                        or metrics["100"] != orig["metrics"]["direct"]
                        or block["terms"][method] != fingerprint(*sealed["terms"][method])):
                    raise ValueError(("Changed decoder endpoints", i, t, method))
                for w, old in zip(("0", "60"), MATCH.get(method, ())):
                    if hashes[w] != orig["hashes"][old] or metrics[w] != orig["metrics"][old]:
                        raise ValueError(("Unmatched replay", i, t, method, w))
                _values(metrics, tuple(map(str, GRID)))
                if preflight:
                    continue
                inp, mode = method.split("_")
                bill = int(src.late_flops-src.neural)+block["neural_inputs"][inp]
                if mode == "injected":
                    bill += block["writes"][inp]
                for w in GRID:
                    cost = bill
                    if w == 100:
                        cost = int(src.direct_flops)
                    elif w == 0 and method == "native_plain":
                        cost = int(src.prior_flops)
                    rows.append(dict(**item, method=method, weight=w, matrix=cost, **metrics[str(w)]))
    receipts = pd.DataFrame(audit)
    if not audit or receipts.duplicated(["suite", "name", "split", "trial"]).any():
        raise ValueError("Duplicate or missing receipts")
    return pd.DataFrame(rows), receipts


def _means(draws: pd.DataFrame) -> pd.DataFrame:
    keys = ["suite", "name", "method", "weight"]
    cols = ["n", "q", "k", "classes", "matrix", "full", *METRICS]
    if len(draws) != 4020*len(METHODS)*len(GRID):
        raise ValueError("Missing score entries")
    if draws.duplicated(keys+["trial", "split"]).any() or not np.isfinite(draws[cols]).all(axis=None):
        raise ValueError("Invalid scores")
    table = draws.groupby(keys, sort=True)
    n = table.size()
    if (n != np.where(n.index.get_level_values(0) == "talent", 3, 90)).any() or len(n) != 238*len(METHODS)*len(GRID):
        raise ValueError("Table counts")
    return table[cols].mean().reset_index()


# ---- Descriptive paired estimates. Coefficient calibration is independent of these outcomes.
@lru_cache(maxsize=24)
def _bootstrap(n: int) -> np.ndarray:
    rng = np.random.default_rng(4099)
    return rng.multinomial(n, np.full(n, 1./n), size=10000).astype(float)/n


def contrasts(weights: dict[str, int], best: dict[str, int]) -> list[tuple[str, str, str, int, str, int]]:
    """Record fairness controls and the favorable grid bound as different estimands."""
    pairs = []
    for name in INPUTS:
        a, b = name+"_plain", name+"_injected"
        for key, v in (("w0", weights[a]), ("w1", weights[b]), ("fixed", 60), ("no_fusion", 0)):
            pairs.append(("write_"+key, name, a, v, b, v))
        for method in (a, b):
            pairs.append(("retune", method, method, 60, method, weights[method]))
            pairs.append(("vs_calibrated", method, method, weights[method], "native_injected", 60))
            if best:
                pairs.append(("vs_oracle_grid", method, method, best[method], "native_injected", 60))
        pairs.append(("each_own", name, a, weights[a], b, weights[b]))
    return pairs


def panels(data: pd.DataFrame, bands: bool = True) -> Iterator[tuple[str, str, str, pd.DataFrame]]:
    """Restrict the mixed primary metrics to their original classes and suites."""
    for suite, tasks in data.groupby("suite"):
        cuts = {"all": tasks}
        if bands:
            cuts.update(long=tasks[tasks.n >= 16384], small=tasks[tasks.n <= 1500], coded=tasks[tasks.classes > 10])
        for band, part in cuts.items():
            if part.empty:
                continue
            yield suite, band, "acc", part
            if suite == "tabarena":
                for metric, group in (("auc", part[part.classes == 2]), ("logloss", part[part.classes > 2])):
                    if len(group):
                        yield suite, band, metric, group


def _pivot(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    rows = frame.pivot(index="name", columns=["method", "weight"], values=metric)
    if rows.shape[1] != len(GRID)*len(METHODS) or rows.isna().any(axis=None):
        raise ValueError("Unpaired tables")
    return rows*(100. if metric == "acc" else 1.)


def summarize(data: pd.DataFrame, weights: dict[str, int]) -> dict[str, pd.DataFrame]:
    """Provide fixed, tuned, and post-hoc results without maximizing within individual tables."""
    summary, pairs, oracle = [], [], []
    for suite, band, metric, frame in panels(data):
        values = _pivot(frame, metric)
        cost = _pivot(frame, "matrix")
        full = _pivot(frame, "full")
        average = values.mean()
        sign = -1 if metric == "logloss" else 1
        info = dict(suite=suite, band=band, metric=metric, tables=len(values))
        savings = 100.*(1.-cost.sum()/full.sum())
        for method, w in average.index:
            summary.append(dict(**info, method=method, weight=w, value=average[method, w],
                                selected=weights[method] == w, matrix=cost[method, w].mean(),
                                saving=savings[method, w]))
        best = {}
        if band == "all":
            for method in METHODS:
                v = min(GRID, key=lambda w: (-sign*average[method, w], abs(w-60), w))
                best[method] = v
                oracle.append(dict(**info, method=method, weight=v, value=average[method, v],
                                   fixed=average["native_injected", 60],
                                   gain=sign*(average["native_injected", 60]-average[method, v])))
        tests = contrasts(weights, best)
        change = np.stack([sign*(values[b, v]-values[a, u]).to_numpy() for _, _, a, u, b, v in tests])
        low, high = np.quantile(_bootstrap(len(values)) @ change.T, [.025, .975], axis=0)
        for (label, arm, a, u, b, v), delta, left, right in zip(tests, change, low, high, strict=True):
            wins = int((delta > 1.e-10).sum())
            losses = int((delta < -1.e-10).sum())
            pairs.append(dict(**info, comparison=label, arm=arm, control=a, w0=u, candidate=b, w1=v,
                              gain=delta.mean(), median=np.median(delta), wins=wins, losses=losses,
                              ties=len(delta)-wins-losses, low=left, high=right))
    return dict(summary=pd.DataFrame(summary), paired=pd.DataFrame(pairs), oracle=pd.DataFrame(oracle))



def stability(draws: pd.DataFrame, weights: dict[str, int]) -> pd.DataFrame:
    """Re-average within table for one seed or one official TabArena repetition/fold at a time."""
    out = []
    for facet in ("trial", "split"):
        sub = draws if facet == "trial" else draws[draws.suite.eq("tabarena")]
        keys = [facet, "suite", "name", "method", "weight"]
        reduced = sub.groupby(keys, as_index=False)[["classes", *METRICS]].mean()
        for key, rows in reduced.groupby(facet):
            for suite, _, metric, panel in panels(rows, bands=False):
                values = _pivot(panel, metric)
                sign = -1 if metric == "logloss" else 1
                for label, arm, a, u, b, v in contrasts(weights, {}):
                    delta = sign*(values[b, v]-values[a, u])
                    out.append(dict(suite=suite, metric=metric, facet=facet, part=key, tables=len(values),
                                    comparison=label, arm=arm, control=a, w0=u, candidate=b, w1=v, gain=delta.mean(),
                                    wins=int((delta > 1.e-10).sum()), losses=int((delta < -1.e-10).sum())))
    return pd.DataFrame(out)


def _choices(data: pd.DataFrame, weights: dict[str, int]) -> pd.DataFrame:
    out = []
    for method, block in data.groupby("method"):
        name = method.split("_")[0]
        for scheme, w in (("own", weights[method]), ("locked", 60), ("unfused", 0),
                          ("w0", weights[name+"_plain"]), ("w1", weights[name+"_injected"])):
            out.append(block[block.weight.eq(w)].assign(scheme=scheme))
    return pd.concat(out, ignore_index=True)


# ---- Archive the exact draws, the full sensitivity curves, and interpretable paired summaries
def main() -> None:
    """Refuse to report incomplete grids and do not select by an official metric."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--out")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight and not (args.out and args.out.isidentifier()):
        parser.error("Specify a new output folder")
    weights, val = validation(args.validation)
    draws, audit = _records(args.preflight, val)
    print("verified draws", len(audit), "validation", val, weights)
    if args.preflight:
        return
    tables = _means(draws)
    result = summarize(tables, weights)
    result.update(draws=draws, tables=tables, receipts=audit, choices_tables=_choices(tables, weights),
                  stability=stability(draws, weights))
    dest = ROOT / args.out
    dest.mkdir(exist_ok=False)
    for name, frame in result.items():
        frame.to_csv(dest / f"{name}.csv", index=False, float_format="%.17g", lineterminator="\n")
    manifest = dict(weights=weights, validation=val, jobs=audit.idx.nunique(), draws=len(audit), grid=len(draws),
                    tables=tables[["suite", "name"]].drop_duplicates().shape[0], worker=code_hash(FILES),
                    reporting=file_hash(Path(__file__)), files={f.name: file_hash(f) for f in dest.glob("*.csv")})
    (dest / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2)+"\n")
    print("complete", dest, len(tables), file_hash(dest / "manifest.json"))


if __name__ == "__main__":
    main()
