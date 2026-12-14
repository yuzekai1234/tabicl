"""Verify the single-pass label bias and every natural anchor at fixed 0.60.

    python scripts/report_rars_mid_formal.py --preflight
    python scripts/report_rars_mid_formal.py --out uj_mid_final

The pairing, table weights and bootstrap follow report_rars_stable_write.py.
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
from study_rars_mid_formal import ALL, ARMS, CHECKS, FILES, OUT, PRIMARY, TAGS


# ---- Nominal bias treatment, uniform, compared to the equal-width null, pad.
REFERENCES = ("full", "full_sparse", "v2", "locked")
PRICES = ("extra",)
PAIRS = (
    ("late", "proposed"), ("late", "base_pad"), ("proposed", "pad"),
    ("base_pad", "base_uniform"), ("pad", "uniform"), ("base_pad", "pad"),
    ("base_uniform", "uniform"), ("base_pad", "uniform"), ("proposed", "uniform"),
    ("late", "uniform"), ("late", "base_uniform"), ("proposed", "base_uniform"),
    ("prior", "write"), ("prior", "base_pad_write"), ("write", "pad_write"),
    ("base_pad_write", "base_uniform_write"), ("pad_write", "uniform_write"),
    ("base_pad_write", "pad_write"), ("base_uniform_write", "uniform_write"),
    ("base_pad_write", "uniform_write"), ("write", "uniform_write"),
    ("raw", "uniform_write"), ("full", "uniform"), ("full_sparse", "uniform"),
)


def _extra(bill: dict, c: int, k: int, q: int) -> int:
    h, d, padded = int(bill["heads"]), int(bill["head"]), 8*((c+7)//8)
    matrix = 4*h*(q+k)*k*padded
    expect = dict(layer=6, heads=h, rows=q+k, keys=k, head=d, extra=padded, matrix=matrix)
    if min(k, q, h, d, c) < 1 or h*d != 512 or bill != expect:
        raise ValueError("Incorrect shape or undercharged attention")
    return matrix


def _price(r: pd.Series, method: str, extra: int) -> tuple[int, int]:
    """Charge the reader even when only its midlayer slots are used."""
    if method in (*CHECKS, *REFERENCES):
        return int(r[method+"_flops"]), 0
    arm = method.removesuffix("_write")
    if arm not in ARMS or extra <= 0:
        raise ValueError("Unknown branch")
    parent = "late_flops" if arm.startswith("base_") else "proposed_flops"
    return int(r[parent])+extra, extra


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
            if (len(views) != 1+int(r.c > 10) or set(row["work"]) != views
                    or row["changes"] != anchor["message"] or len(row["marker"]) != 64
                    or set(row["hashes"]) != set(ALL) or any(len(v) != 64 for v in row["hashes"].values())):
                raise ValueError(("Unpaired matrix widths or displacements", i, t))
            extra = sum(_extra(v, r.c, r.k, r.q) for v in row["work"].values())
            audit.append(dict(**item, extra=extra, width=8*((r.c+7)//8), views=len(views), output=row["output"],
                              signal=row["field"], support=r.assigned, folds=r.folds, code=r.code, seed=r.seed,
                              marker=row["marker"], weight=row["weight"], main=result["main_sha"], file=file_hash(path),
                              **{name+"_hash": row["hashes"][name] for name in ALL}))
            for method in (*ALL, *REFERENCES):
                if method in REFERENCES:
                    metric = {k: r[method+"_"+k] for k in METRICS}
                else:
                    metric = row["metrics"][method]
                total, inc = _price(r, method, extra)
                rows.append(dict(**item, method=method, matrix=total, **metric, extra=inc))
    data = pd.DataFrame(rows)
    audit = pd.DataFrame(audit)
    if (data.empty or data.duplicated(["idx", "trial", "method"]).any()
            or audit.duplicated(["idx", "trial"]).any()):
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
                            stability=_stability(data)).items():
        frame.to_csv(target / f"{name}.csv", index=False, float_format="%.17g", lineterminator="\n")
    report = dict(worker=fingerprint(FILES), reporting=file_hash(Path(__file__)),
                  rows=len(data), draws=len(audit), files={p.name: file_hash(p) for p in target.glob("*.csv")})
    (target / "manifest.json").write_text(json.dumps(report, sort_keys=True, indent=2)+"\n")
    print("verified", len(tables), "table endpoints")


if __name__ == "__main__":
    main()
