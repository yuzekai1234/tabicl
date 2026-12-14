"""Table-paired formal follow-up of delete-one slope correction, at fixed 0.60.

    python scripts/report_rars_stable_write.py --preflight
    python scripts/report_rars_stable_write.py --out uj_stable

Does not choose any weight, grouping, or prediction from official results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_reg_data import file_hash
from _rars_reg_run import fingerprint
from _rars_value_ledger import METRICS, SEEDS, _values
from report_rars_column_formal import _bootstrap, panels
from report_rars_union_inputs import _read
from study_rars_reg_bank import ROOT
from study_rars_stable_write import ALL, ARMS, CHECKS, FILES, OUT, PRIMARY, TAGS


# ---- Match the study, including the original isometric shortcut
REFERENCES = ("full", "full_sparse", "v2", "locked")
UNIT = ["suite", "name"]
PRICES = ("matmul", "solve", "inverse_est", "other_linalg_calls")
PAIRS = (
    ("late", "proposed"), ("late", "corrected"), ("proposed", "corrected"), ("isometric", "corrected"),
    ("proposed", "isometric"), ("late", "isometric"), ("skill", "corrected"), ("proposed", "skill"),
    ("late", "skill"), ("corrected_residual", "corrected"), ("corrected_inverse", "corrected"),
    ("proposed", "corrected_residual"), ("proposed", "corrected_inverse"), ("prior", "corrected_write"),
    ("write", "corrected_write"), ("isometric_write", "corrected_write"), ("prior", "write"),
    ("prior", "isometric_write"), ("full", "corrected"), ("full_sparse", "corrected"),
    ("v2", "corrected"), ("locked", "corrected"),
)


def _records(preflight: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    ref = _read(PRIMARY / "report" / "draws.csv").set_index(["idx", "trial"], verify_integrity=True)
    if len(ref) != 4020:
        raise ValueError("Primary draw count")
    code, rows, audit = fingerprint(FILES), [], []
    for i in range(1340):
        path = OUT / f"{i}.json"
        if preflight and not path.is_file():
            continue
        parent = PRIMARY / path.name
        source = json.loads(parent.read_text())
        result = json.loads(path.read_text())
        if (source["meta"] != result["meta"] or result["meta"]["idx"] != i
                or result["main_sha"] != file_hash(parent) or result["code_sha"] != code):
            raise ValueError(("Unmatched split", i))
        for t, anchor, row in zip(SEEDS, source["rows"], result["rows"], strict=True):
            r = ref.loc[(i, str(t))]
            if (row["field"] != r.evidence_hash or row["weight"] != .60 or row["output"] != r.direct_score_hash
                    or row["trial"] != t or row["k"] != (r.n+3)//4 or r.dataset != result["meta"]["dataset"]
                    or any(row[key] != r[key] for key in TAGS if key != "trial")
                    or any(row["hashes"][x] != anchor["hashes"][x] for x in CHECKS)
                    or any(row["metrics"][x] != anchor["metrics"][x] for x in CHECKS)):
                raise ValueError(("Changed controls", i, t))
            _values(row["metrics"], ALL)
            item = dict(suite=r.suite, name=r.dataset, idx=i, trial=t, split=r.split, n=r.n, q=r.q, k=r.k,
                        classes=r.c, full=r.full_flops)
            views = set(anchor["message"])
            if (len(views) != 1+int(r.c > 10) or any(set(row[k]) != views for k in ("work", "changes", "factors"))):
                raise ValueError("Missing head")
            for h in sorted(views):
                factor = row["factors"][h]
                if (set(factor) != set(ARMS) or any(factor[x] != factor["corrected"] for x in ARMS if x != "skill")
                        or any(len(v) != 3 or min(v) < 0. or max(v) > 1. for v in factor.values())
                        or row["changes"][h]["proposed"] != anchor["message"][h]):
                    raise ValueError(("Changed coefficient or direction", i, t, h))
                for arm in ("corrected", "skill"):
                    a, b, q = factor[arm]
                    audit.append(dict(**item, view=h, method=arm, first=a, second=b, query=q,
                                      half=(a+b)/2., zero=int(q == 0.), one=int(q == 1.),
                                      step=row["changes"][h][arm], evidence=row["field"], support=r.assigned,
                                      folds=r.folds, code=r.code, seed=r.seed, weight=row["weight"],
                                      main=result["main_sha"], file=file_hash(path)))
            prices = {a: {key: sum(v[a].get(key, 0) for v in row["work"].values()) for key in PRICES}
                      for a in ("proposed", "isometric", *ARMS)}
            for method in (*ALL, *REFERENCES):
                if method in REFERENCES:
                    metric = {k: r[method+"_"+k] for k in METRICS}
                else:
                    metric = row["metrics"][method]
                arm = method.removesuffix("_write") if method != "write" else "proposed"
                if arm in prices:
                    bill = prices[arm]
                    total = r.late_flops+bill["matmul"]
                    if method in CHECKS and total != r[method+"_flops"]:
                        raise ValueError(("Changed price", i, t, method))
                else:
                    bill = dict.fromkeys(PRICES, 0)
                    total = r[method+"_flops"]
                rows.append(dict(**item, method=method, matrix=total, **metric, **bill))
    data = pd.DataFrame(rows)
    audit = pd.DataFrame(audit)
    if (data.empty or data.duplicated(["idx", "trial", "method"]).any()
            or audit.duplicated(["idx", "trial", "method", "view"]).any()):
        raise ValueError("Missing or duplicate endpoints")
    if not np.isfinite(data.select_dtypes("number")).all(axis=None):
        raise ValueError("Invalid data")
    return data, audit


def _aggregate(draws: pd.DataFrame, facet: str | None = None) -> pd.DataFrame:
    keys = ["name", "suite", "method"]
    cols = ["n", "q", "k", "classes", "full", "matrix", *METRICS, *PRICES]
    if facet is not None:
        keys.append(facet)
    by = draws.groupby(keys, sort=True)
    if facet is None:
        sizes = by.size()
        if (len(sizes) != 238*len((*ALL, *REFERENCES))
                or (sizes != np.where(sizes.index.get_level_values("suite") == "tabarena", 90, 3)).any()):
            raise ValueError("Missing draws")
    return by[cols].mean().reset_index()


# ---- Freeze the sign convention for differences throughout
def summarize(data: pd.DataFrame, main: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return means and positive-is-better deltas in original AUC/NLL or percentage points."""
    stats, pairs = [], []
    for suite, band, metric, frame in panels(data, bands=main):
        values = frame.pivot(index="name", columns="method", values=metric)*(100. if metric == "acc" else 1.)
        if values.isna().any(axis=None) or set(values) != set((*ALL, *REFERENCES)):
            raise ValueError("Unpaired data")
        info = dict(suite=suite, band=band, metric=metric, tables=len(values))
        if main:
            costs = frame.groupby("method")[["full", "matrix", *PRICES]].mean()
            for method, x in costs.iterrows():
                stats.append(dict(**info, method=method, value=values[method].mean(),
                                  saving=100.*(1.-x.matrix/x.full), **x.to_dict()))
        sign = -1. if metric == "logloss" else 1.
        change = np.stack([sign*(values[b]-values[a]).to_numpy() for a, b in PAIRS])
        bounds = np.quantile(_bootstrap(len(values)) @ change.T, [.025, .975], axis=0) if main else None
        for j, ((a, b), d) in enumerate(zip(PAIRS, change, strict=True)):
            w, l = int((d > 1.e-10).sum()), int((d < -1.e-10).sum())
            row = dict(**info, control=a, method=b, gain=d.mean(), median=np.median(d), wins=w, ties=len(d)-w-l,
                       losses=l)
            if main:
                row.update(low=bounds[0, j], high=bounds[1, j], best=values.index[d.argmax()],
                           worst=values.index[d.argmin()])
            pairs.append(row)
    return pd.DataFrame(stats), pd.DataFrame(pairs)


def _stability(draws: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for name in ("split", "trial"):
        source = draws[draws.suite.eq("tabarena")] if name == "split" else draws
        for key, group in _aggregate(source, name).groupby(name):
            parts.append(summarize(group, main=False)[1].assign(facet=name, part=key))
    return pd.concat(parts, ignore_index=True)


def _gates(audit: pd.DataFrame) -> pd.DataFrame:
    names = ["first", "second", "query", "half", "zero", "one", "classes", "n"]
    table = audit.groupby(UNIT+["method"], as_index=False)[names].mean()
    stats = []
    for suite, band, metric, block in panels(table):
        for label, data in block.groupby("method"):
            stats.append(dict(suite=suite, band=band, metric=metric, method=label, tables=len(data),
                              **data[names[:6]].mean().to_dict(), med_query=data["query"].median()))
    return pd.DataFrame(stats)


def main() -> None:
    """Require all original anchors to match before recomputing benchmark means."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight and not (args.out and args.out.isidentifier()):
        parser.error("Specify a fresh destination")
    data, audit = _records(args.preflight)
    print("checked", len(data), len(audit), "splits", data.idx.nunique())
    if args.preflight:
        print(data.groupby("method")[list(PRICES)].mean().to_string())
        return
    tables = _aggregate(data)
    stats, pairs = summarize(tables)
    target = ROOT / args.out
    target.mkdir(exist_ok=False)
    for name, frame in dict(draws=data, receipts=audit, tables=tables, summary=stats, paired=pairs,
                            stability=_stability(data), gates=_gates(audit)).items():
        frame.to_csv(target / f"{name}.csv", index=False, float_format="%.17g", lineterminator="\n")
    report = dict(worker=fingerprint(FILES), reporting=file_hash(Path(__file__)),
                  rows=len(data), heads=len(audit)//2, files={p.name: file_hash(p) for p in target.glob("*.csv")})
    (target / "manifest.json").write_text(json.dumps(report, sort_keys=True, indent=2)+"\n")
    print("verified", len(tables), "table endpoints")


if __name__ == "__main__":
    main()
