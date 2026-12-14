"""Verify the entire paired readout deployment and all frozen contrasts on A800.

    python scripts/report_rars_near_official.py --audit 5
    python scripts/report_rars_near_official.py --out uj_near_official

An audit is never used to print or publish performance on a partial panel.
Positive deltas always mean improvement. Primary scores use table means.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

import study_rars_near_official as sources
from _rars_reg_data import file_hash
from _rars_reg_run import fingerprint as code_hash
from _rars_value_ledger import CHARGES, METRICS, _values
from compare_selective_paper import SEEDS
from report_rars_union import JOIN, _receipt
from report_rars_value import B, _pair_stats, compare, reduce_draws, resources, stability, summary
from study_rars_near_official import ANCHORS, ARMS, FILES, OUT, PRIMARY, TAGS, WEIGHTS
from study_rars_reg_bank import ROOT
from study_rars_value import BASE, fingerprint


# ---- User-facing names: proposed changes the local observation in the input field and in the readout
BASIS = {
    "old/off": "baseline_late", "old/old": "baseline", "old/near": "input",
    "near/off": "late", "near/old": "output", "near/near": "proposed",
}
NAMES = {a: a for a in ARMS if "/" not in a}
NAMES.update({f"{w}/{tag}": name+("" if w == 60 else str(w)) for w in WEIGHTS for tag, name in BASIS.items()})
METHODS = ("full", "full_sparse", "v2", *NAMES.values())
PAIRS = [("raw", "prior"), ("prior", "write"), ("write", "write_new"), ("direct", "direct_new")]
for w in ("", "70", "80"):
    for a, b in (("baseline", "proposed"), ("baseline_late", "late"), ("baseline_late", "baseline"),
                 ("late", "proposed"), ("baseline", "input"), ("input", "proposed"), ("output", "proposed"),
                 ("baseline", "output"), ("late", "output")):
        PAIRS.append((a+w, b+w))
    PAIRS.extend((a, b+w) for a in ("full", "full_sparse") for b in ("proposed", "late"))
PAIRS.extend([("late80", "proposed70"), ("baseline_late80", "proposed"), ("write", "proposed"),
              ("direct_new", "proposed"), ("raw", "proposed"), ("v2", "proposed")])
MAIN = [("late", "proposed"), ("baseline", "proposed"), ("baseline_late", "late"),
        ("late70", "proposed70"), ("late80", "proposed80"), ("full", "proposed"), ("full_sparse", "proposed")]


def charge(original: dict, held: list[dict], calibration: dict) -> dict:
    """Retain the entire original bill and charge repeated metric estimation in the main total."""
    if len(held) != 5 or min(calibration.get("matmul", 0), original["proposed"]) <= 0:
        raise ValueError("Missing bill")
    result = dict(original, variant="near")
    extra = [item["work"][part] for item in held for part in ("metric", "transform", "local")]
    for key in CHARGES:
        result[key] += sum(work.get(key, 0) for work in [*extra, calibration])
    if any(result[kind+"_fits"] != 5 for kind in ("boost", "extra")):
        raise ValueError("Missing original tree work")
    n = sum(item.get("matmul", 0) for item in extra)
    repeated = sum(item["work"]["metric"]["matmul"] for item in held)
    c = calibration["matmul"]
    result.update(extra_read=n, extra_calibration=c, repeated=repeated)
    for key in ("read", "late", "proposed"):
        result[key] += n+c
    result["shared"] = result["proposed"]-repeated
    result["extended"] = result["proposed"]+result["solve"]+result["eig_est"]
    if (result["matmul"]+result["neural"] != result["proposed"]
            or result["proposed"] != result["late"]+result["write"] or n <= repeated):
        raise ValueError("Missing arithmetic")
    return result


def _work(old: dict, new: dict) -> dict[str, int]:
    costs = {"raw": old["selection"]+old["neural"], "prior": old["selection"]+old["neural"],
             "direct": old["late"]-old["neural"], "direct_new": new["late"]-new["neural"],
             "write": old["proposed"], "write_new": new["proposed"]}
    for tag, name in NAMES.items():
        if "/" not in tag:
            continue
        _, output, state = tag.split("/")
        receipt = old if output == "old" and state != "near" else new
        costs[name] = receipt["late" if state == "off" else "proposed"]
    return {name+"_flops": v for name, v in costs.items()}


def _check(meta: dict, row: dict, anchor: dict, pos: int, measurement: str) -> list[dict]:
    if (row["trial"] != SEEDS[pos] or any(row[k] != anchor[k] for k in TAGS)
            or row["k"] != (meta["n"]+3)//4 or row["field"] != anchor["field"]
            or row["stages"]["base"]["matmul"] != anchor["calibration"]["matmul"]
            or set(row["hashes"]) != set(ARMS) or len(row["terms"]) != 1+int(meta["c"] > 10)):
        raise ValueError("Mismatched split, budget or observations")
    for i, h in enumerate(row["terms"]):
        if (h["view"] != anchor["trace"][i]["view"] or h["old"] != anchor["message"]["head"+str(i)]
                or any(len(t) != 64 for t in h.values())):
            raise ValueError("Mismatched injection certificate")
    for key, original in ANCHORS.items():
        if row["hashes"][key] != anchor["hashes"][original] or row["metrics"][key] != anchor["metrics"][original]:
            raise ValueError("Mismatched reference")
    held = row["held"]
    u, k = meta["n"]-row["k"], row["k"]
    if ([r["ref"] for r in held] != ["omitted", "fold1", "fold2", "fold3", "whole"]
            or len({r["positions"] for r in held}) != 5 or sum(r["rows"] for r in held[1:4]) != u
            or any(r["refs"]+r["rows"] != u or abs(r["rows"]-u/3) >= 1 for r in held[1:4])
            or held[0]["refs"] != u or held[0]["rows"] != k+meta["q"]
            or held[-1]["refs"] != meta["n"] or held[-1]["rows"] != meta["q"]
            or any(len(item["hash"]) != 64 or item["work"]["local"]["solve"] <= 0 for item in held)):
        raise ValueError("Incomplete reader observations")
    receipts = []
    for item in held:
        work = item["work"]
        receipts.append(dict({k: v for k, v in item.items() if k != "work"}, split_id=meta["idx"], trial=row["trial"],
                             source=measurement, draw=pos, original=row["assigned"], field=row["new_field"],
                             fit=work["metric"]["matmul"], transform=work["transform"].get("matmul", 0),
                             local=work["local"]["matmul"], solve=work["local"]["solve"]))
    return receipts


# ---- Independently reload every sealed prediction and each of the 20,100 localized measurement receipts
def collect(limit: int = 0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate all records and join earlier Full, same-code Full and v2 endpoints."""
    data, bills, records = [], [], []
    lock = sources.decision()
    worker, source = code_hash(FILES), code_hash(sources.SOURCES)
    for idx in range(1340):
        path = OUT / f"{idx}.json"
        if limit and not path.exists():
            continue
        doc = json.loads(path.read_text())
        original = json.loads((PRIMARY / path.name).read_text())
        compact = json.loads((BASE / "compact" / "scores" / path.name).read_text())
        meta = doc["meta"]
        bundle = path.with_suffix(".pt")
        if (doc["parent"] != file_hash(PRIMARY / path.name) or doc["prediction"] != file_hash(bundle)
                or doc["lock"] != lock or doc["worker"] != worker or doc["source"] != source
                or meta["idx"] != idx or meta != original["meta"] or compact["meta"] != meta or len(doc["rows"]) != 3):
            raise ValueError(("Missing identity", idx))
        sealed = json.loads(bundle.with_suffix(".sealed").read_text())
        if sealed != {k: v for k, v in doc.items() if k != "rows"}:
            raise ValueError("Score receipt differs from label-blind archive")
        archived = torch.load(bundle, weights_only=True, map_location="cpu")
        if any(archived[k] != doc[k] for k in ("meta", "lock", "source", "worker", "parent")):
            raise ValueError("Mismatch between output and scores")
        for i, (draw, item, previous, old) in enumerate(zip(
            doc["rows"], archived["items"], original["rows"], compact["rows"], strict=True,
        )):
            if (json.loads(json.dumps(item["certificate"])) != {k: v for k, v in draw.items() if k != "metrics"}
                    or any(fingerprint(item["logits"][a]) != draw["hashes"][a] for a in ARMS)):
                raise ValueError("In-memory counterfactuals were modified")
            records.extend(_check(meta, draw, previous, i, source))
            base, _ = _receipt(meta, old, previous)
            bill = charge(base, draw["held"], draw["stages"]["extra"])
            bills.extend((dict(base, extra_read=0, extra_calibration=0, repeated=0, shared=base["proposed"]), bill))
            values = _values({NAMES[k]: v for k, v in draw["metrics"].items()}, tuple(NAMES.values()))
            row = dict(meta, **{k: draw[k] for k in TAGS}, **values, **_work(base, bill))
            row.update(artifact=doc["prediction"], old_field=draw["field"], new_field=draw["new_field"],
                       old_readout=draw["hashes"]["direct"], new_readout=draw["hashes"]["direct_new"],
                       verified=len(ANCHORS), extended=bill["extended"])
            data.append(row)
        if limit and len(data) >= 3*limit:
            break
    if not data or not limit and len(data) != 4020:
        raise ValueError("Missing trials")
    keys = [*JOIN, "neural", "selection"]
    cols = [a+"_"+m for a in ("full", "full_sparse", "v2", "proposed", "late") for m in (*METRICS, "flops")]
    full = pd.read_csv(PRIMARY / "report" / "draws.csv", usecols=keys+cols, dtype={"split": str})
    if len(full) != 4020:
        raise ValueError("Incomplete previous report")
    original = full.rename(columns={c: "locked_"+c for c in cols if c.startswith(("proposed_", "late_"))})
    merged = pd.DataFrame(data).merge(original, on=keys, validate="1:1")
    if len(merged) != len(data):
        raise ValueError("Reference identity drift")
    for tag, local in (("proposed", "baseline"), ("late", "baseline_late")):
        for key in (*METRICS, "flops"):
            if not np.allclose(merged["locked_"+tag+"_"+key], merged[local+"_"+key], atol=1.e-12, rtol=0.):
                raise ValueError("Historical prediction or cost mismatch")
    return merged, pd.DataFrame(bills), pd.DataFrame(records)



# ---- Readout by write interaction, on the same table with identically weighted controls
def _interactions(tables: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate the extra effect of injection at a fixed new vs fixed original readout."""
    rows, stats, tl = [], [], []
    rng = np.random.default_rng(465373)
    ta = tables.suite.eq("tabarena")
    for suite, metric, mask in (("tabarena", "acc", ta), ("tabarena", "auc", ta & tables.c.eq(2)),
                                ("tabarena", "logloss", ta & tables.c.gt(2)), ("talent", "acc", ~ta),
                                ("talent", "logloss", ~ta)):
        part = tables[mask]
        boot = rng.integers(len(part), size=(B, len(part)), dtype=np.int32)

        def values(name: str) -> np.ndarray:
            return part[name+"_"+metric].to_numpy()*{"acc": 100., "auc": 1., "logloss": -1.}[metric]

        if suite == "talent" and metric == "logloss":
            for old, new in PAIRS:
                tl.append(dict(suite=suite, band="all", metric=metric, control=old, arm=new, tables=len(part),
                               baseline=-values(old).mean(), score=-values(new).mean(),
                               **_pair_stats(values(new)-values(old), boot)))
        for w in WEIGHTS:
            suffix = str(w) if w != 60 else ""
            a, b, d, e, i, out = (values(t+suffix) for t in
                                   ("baseline_late", "baseline", "late", "proposed", "input", "output"))
            terms = dict(original_write=b-a, write=e-d, readout=out-b, readout_when_off=d-a, at_old_output=i-a,
                         at_new_output=out-d, input=i-b, input_after=e-out, readout_after=e-i, change=e-b,
                         interaction=(e-out)-(i-b), write_change=(e-d)-(b-a), total=e-a)
            if not (np.allclose(terms["interaction"], terms["readout_after"]-terms["readout"], atol=1.e-12)
                    and np.allclose(terms["total"], terms["readout_when_off"]+terms["write"], atol=1.e-12)
                    and np.allclose(terms["change"], terms["input_after"]+terms["readout"], atol=1.e-12)):
                raise ValueError("Factorization mismatch")
            for j, dataset in enumerate(part.dataset):
                rows.append(dict(suite=suite, dataset=dataset, metric=metric, weight=w,
                                 **{k: t[j] for k, t in terms.items()}))
            for name, array in terms.items():
                stats.append(dict(suite=suite, metric=metric, tables=len(part), weight=w, effect=name,
                                  **_pair_stats(array, boot)))
    return pd.DataFrame(rows), pd.DataFrame(stats), pd.DataFrame(tl)


def main() -> None:
    """Export only if all datasets and draws match the original protocol."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    parser.add_argument("--audit", type=int, default=0)
    args = parser.parse_args()
    if args.audit < 0 or (args.out is None) == (args.audit == 0):
        raise ValueError("Select either audit count or complete export")
    draws, bills, receipts = collect(args.audit)
    if args.audit:
        print("verified", len(draws), "draws", len(receipts), "expanded fits", int(draws.verified.sum()), "anchors")
        return
    if (not args.out.isidentifier() or len(receipts) != 20100
            or receipts.duplicated(["split_id", "trial", "ref"]).any()):
        raise ValueError("New directory and unique references required")
    splits, tables = reduce_draws(draws)
    stable, persistence = stability(draws, splits, MAIN)
    contributions, effects, tl = _interactions(tables)
    paired = pd.concat((compare(tables, PAIRS), tl), ignore_index=True)
    export = dict(draws=draws, receipts=receipts, bills=bills, splits=splits, tables=tables,
                  summary=summary(tables, METHODS), paired=paired, resources=resources(bills, tables),
                  stability=stable, persistence=persistence, contributions=contributions, effects=effects)
    out = ROOT / args.out
    out.mkdir(exist_ok=False)
    for key, frame in export.items():
        frame.to_csv(out / (key+".csv"), index=False, lineterminator="\n", float_format="%.17g")
    record = dict(tables=len(tables), splits=len(splits), trials=len(draws), fits=len(receipts), mapping=NAMES,
                  existing=int(draws.verified.sum()), new_predictions=len(draws)*len(ARMS),
                  worker=code_hash(FILES), observations=code_hash(sources.SOURCES), decision=sources.LOCK,
                  report=code_hash(("report_rars_near_official.py", "report_rars_union.py",
                                    "report_rars_value.py", "report_rars_compact.py")),
                  artifacts={p.name: file_hash(p) for p in out.glob("*.csv")})
    (out / "manifest.json").write_text(json.dumps(record, indent=2, sort_keys=True)+"\n")
    print("verified", len(tables), len(splits), len(draws), len(receipts), int(draws.verified.sum()))


if __name__ == "__main__":
    main()
