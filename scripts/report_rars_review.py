"""Build a self-contained review file from the verified, table-level RARS results.

    python scripts/report_rars_review.py --out uj_review
    python scripts/report_rars_review.py --docs --out uj_review_clone

Run on the A800 deployment. For --docs a separate checkout supplies the CSVs
under docs/rars_unified. This program uses no predictions or outcome vectors.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

from verify_rars_unified import BASE, FOLDERS, ROOT


# ---- Identical compact files are available in the source worktree and in the private A800 reports
SOURCES = {
    **FOLDERS, "cpaths": ROOT / "uj_cpaths", "ppaths": ROOT / "uj_ppaths", "spaths": ROOT / "uj_spaths",
    "verification": ROOT / "uj_cross02",
}
PROTOCOLS = ("classification", "paper", "single")
DOSES = ("p25", "p50", "p100")
MIXES = {"60": ("late", "proposed"), "w0": ("late", "fixed"), "w1": ("matched", "proposed")}
ROUTES = ("on", "take_a", "block_a", "take_v", "block_v", "phi_a", "phi_v", "phi_r")
LABELS = ("full", "aligned", "cut", "write", "reader", "deployment", "prior_work", "baseline", "isometric", *DOSES)
TEMPLATE = Path(__file__).with_name("rars_review_template.html")


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _index(rows: list[dict], fields: tuple[str, ...]) -> dict:
    lookup = {tuple(row[key] for key in fields): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Unexpected multiple rows for "+str(fields))
    return lookup


def _close(x: float, y: float) -> None:
    if not isclose(float(x), float(y), rel_tol=2.e-10, abs_tol=1.e-10):
        raise ValueError(("Disagreement with a previously verified table", x, y))


def _gain(metric: str, before: float, after: float) -> float:
    if metric == "rmse":
        return 100.*(1.-after/before)
    return (after-before)*{"acc": 100., "logloss": -1., "auc": 1., "r2": 1.}[metric]


def _compact(x: float) -> float:
    if not isfinite(x):
        raise ValueError("Cannot ship missing data")
    return float(format(x, ".13g"))


def _format_scores(values: list[float]) -> dict:
    return {k: _compact(x) for k, x in zip(LABELS, values, strict=True)}


def _path(row: dict | None, donor: str, metric: str, x: float, y: float) -> dict:
    change = _gain(metric, x, y)
    if row is None:
        return dict(before=_compact(x), after=_compact(y), on=_compact(change))
    if row["donor"] != donor or row["metric"] != metric:
        raise ValueError("Different donor or metric")
    _close(x, row["off"])
    _close(change, row["on"])
    _close(change, sum(float(row[name]) for name in ("phi_a", "phi_v", "phi_r")))
    _close(change-float(row["block_a"]), row["need_a"])
    return dict(before=_compact(x), after=_compact(y), **{k: _compact(float(row[k])) for k in ROUTES})


class Catalog:
    """Bind the compact, official source files to an auditable HTML snapshot."""

    def __init__(self, docs: bool):
        self.docs = docs
        self.hashes = {}

    def load(self, name: str, table: str = "tables") -> list[dict]:
        """Record the exact files used by the review."""
        folder = BASE / "docs" / "rars_unified" / name if self.docs else SOURCES[name]
        src = folder / (table+".csv")
        self.hashes[name+"/"+src.name] = _digest(src)
        with src.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    def classes(self) -> list[dict]:
        """Pair the deployment with its own original vocabulary and the alternative Full encoding."""
        rows = self.load("classification")
        access = _index(self.load("read_classification"), ("suite", "dataset"))
        path = _index(self.load("cpaths", "effects"), ("suite", "dataset", "metric", "donor"))
        out = []
        if len(_index(rows, ("suite", "dataset"))) != 238 or len(access) != 238 or len(path) != 552:
            raise ValueError("Incomplete classification")
        for rec in rows:
            suite, name = rec["suite"], rec["dataset"]
            dose = access[suite, name]
            c = int(float(rec["c"]))
            for field in ("n", "k", "q", "c", "full_flops", "raw_acc", "proposed_acc"):
                _close(rec[field], dose[field])
            methods = ("full", "full_sparse", "raw", "write", "direct", "proposed", "frame", "forest", "isometric")
            costs = [float(rec[m+"_flops"]) for m in methods]+[float(dose[p+"_proposed_flops"]) for p in DOSES]
            metrics = ["acc"]
            if suite == "tabarena":
                metrics.append("auc" if c == 2 else "logloss")
            for metric in metrics:
                suffix = "_"+metric
                effect = path[suite, name, metric, "60"]
                _close(rec["n"], effect["n"])
                _close(rec["k"], effect["k"])
                values = [float(rec[m+suffix]) for m in methods]+[float(dose[p+"_proposed"+suffix]) for p in DOSES]
                paired = _path(effect, "60", metric, float(rec["late"+suffix]), float(rec["proposed"+suffix]))
                out.append(dict(panel="classification", suite=suite, name=name, metric=metric, c=c,
                                views=int(float(effect["views"])), n=float(rec["n"]), k=float(rec["k"]),
                                d=float(rec["d"]), q=float(rec["q"]), scores=_format_scores(values),
                                work=_format_scores(costs), contrasts={"60": paired}))
        return out

    def regression(self, panel: str, preview: bool) -> list[dict]:
        """Keep the two weight donors and all view counts separate."""
        main = _index(self.load(panel), ("suite", "name", "method"))
        source = [r for r in self.load("read_regression") if r["protocol"] == panel]
        access = _index(source, ("suite", "name", "method"))
        path = {} if preview else _index(self.load(panel[0]+"paths", "effects"),
                                         ("suite", "dataset", "metric", "donor"))
        jobs = sorted((s, name) for s, name, method in main if method == "proposed")
        if len(jobs) != 113 or (not preview and len(path) != 678):
            raise ValueError("Incomplete regression")
        out = []
        for suite, name in jobs:
            rec = main[suite, name, "proposed"]
            if rec["protocol"] != panel:
                raise ValueError(panel)
            keys = ("full", "full", "subset", "write", "reader", "proposed", "previous", "previous", "isometric")
            methods = [main[suite, name, key] for key in keys]
            methods.extend(access[suite, name, key+"_proposed"] for key in DOSES)
            for method in methods[-len(DOSES):]:
                for field in ("n", "k", "q", "views", "full_matrix", "full_rmse"):
                    _close(rec[field], method[field])
            for metric in ("rmse", "r2"):
                by_donor = {}
                for donor in ("w0", "w1"):
                    effect = None if preview else path[suite, name, metric, donor]
                    if effect is not None:
                        for f in ("n", "k", "q", "views"):
                            _close(rec[f], effect[f])
                    a, b = (float(main[suite, name, t][metric]) for t in MIXES[donor])
                    by_donor[donor] = _path(effect, donor, metric, a, b)
                out.append(dict(panel=panel, suite=suite, name=name, metric=metric, c=0,
                                views=float(rec["views"]), n=float(rec["n"]), k=float(rec["k"]),
                                d=float(rec["d"]), q=float(rec["q"]),
                                scores=_format_scores([float(d[metric]) for d in methods]),
                                work=_format_scores([float(d["matrix"]) for d in methods]), contrasts=by_donor))
        return out


# ---- Check all 12 matched headline comparisons against the existing independent reconstruction
def _validate(records: list[dict], control: list[dict]) -> dict:
    keys = set()
    for r in records:
        key = (r["suite"], r["panel"], r["name"], r["metric"])
        if (key in keys or r["panel"] not in PROTOCOLS or not -.00001 <= r["k"]-.25*r["n"] <= .75001
                or min(r["work"].values()) <= 0. or r["views"] < 1.):
            raise ValueError(("Duplicate, resource or depth-budget failure", key))
        keys.add(key)
    if len(keys) != 728:
        raise ValueError(("Expected 276 classification and 452 regression metrics", len(keys)))
    inspected = []
    for row in control:
        if row["read"] != "main":
            continue
        real = row["task"] == "regression"
        if real and (row["control"], row["treatment"]) == ("late", "proposed"):
            continue
        panel = row["protocol"] if real else "classification"
        metric, suite = row["metric"], row["suite"]
        donor = next(k for k, pair in MIXES.items() if pair == (row["control"], row["treatment"]))
        rows = [r for r in records if (r["panel"], r["suite"], r["metric"]) == (panel, suite, metric)]
        if len(rows) != int(row["tables"]):
            raise ValueError("Missing matching rows")
        changes = [r["contrasts"][donor]["on"] for r in rows]
        ratio = sum(r["work"]["deployment"] for r in rows)/sum(r["work"]["full"] for r in rows)
        deployed = (median(r["scores"]["deployment"]/r["scores"]["full"] for r in rows) if real
                    else mean(r["scores"]["deployment"] for r in rows))
        _close(deployed, row["deployment_score"])
        _close(100.*(1.-ratio), row["deployment_save_pct"])
        _close(mean(changes), row["delta"])
        _close(median(changes), row["median"])
        tol = 0. if real else 1.e-12
        _close(sum(x > tol for x in changes), row["wins"])
        _close(sum(x < -tol for x in changes), row["losses"])
        inspected.append((panel, suite, metric, donor))
    if len(set(inspected)) != 12:
        raise ValueError("Missing an official headline comparison")
    return dict(measurements=len(keys), verified=len(inspected), classification=238, regression=113)


def _page(template: str, rows: list[dict], preview: bool) -> str:
    if template.count("__RARS_DATA__") != 1:
        raise ValueError("Expected a single typed data slot")
    payload = json.dumps(dict(items=rows, preview=preview), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    return template.replace("__RARS_DATA__", payload)


def main() -> None:
    """Emit a portable offline record with exact source hashes and no external scripts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--preview", action="store_true",
                        help="Internal layout test before the regression paths complete. Never use as the report.")
    args = parser.parse_args()
    if not args.out.isidentifier() or (args.preview and "preview" not in args.out):
        raise ValueError("Use a new, unambiguous output folder")
    source = Catalog(args.docs)
    records = source.classes()
    for panel in PROTOCOLS[1:]:
        records.extend(source.regression(panel, args.preview))
    manifest = _validate(records, source.load("verification", "verified"))
    content = _page(TEMPLATE.read_text(encoding="utf-8"), records, args.preview)
    dest = ROOT / args.out
    dest.mkdir(exist_ok=False, parents=True)
    file = dest / "review.html"
    file.write_text(content, encoding="utf-8")
    manifest.update(preview=args.preview, sources=source.hashes, script=_digest(Path(__file__)),
                    template=_digest(TEMPLATE), review=_digest(file), size=file.stat().st_size)
    (dest / "review_manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2)+"\n")
    print(manifest)


if __name__ == "__main__":
    main()
