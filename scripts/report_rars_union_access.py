"""Authenticated 3-by-3 reading study for the joint classification operator.

    python scripts/report_rars_union_access.py --audit-only
    python scripts/report_rars_union_access.py --out results/value/union_access/report

Use an output-side prior across each fixed-output family. Retain actual raw
truncation, all native costs and the locked primary treatment for comparison.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_value_ledger import METRICS, SCOPES, SEEDS, _memory, _values, digest
from report_rars_union import JOIN
from report_rars_value import INCREMENTS, READOUT, compare, increments, reduce_draws, resources, stability, summary
from study_rars_union_access import ARMS, CROSS, OUT, PRIMARY, TAGS
from study_rars_value import BASE

PREVIOUS = ("full", "v2", "prior", "write", "late", "proposed")


# ---- Build fixed-output and fixed-injection families, keeping the diagonals visible
def name(w: str, o: str) -> str:
    """Resolve any factorial cell without a second copy of a diagonal prediction."""
    return w+"_proposed" if w == o else f"w{w[1:]}_o{o[1:]}"


def contrasts() -> list[tuple]:
    """All directional contrasts with exactly one manipulated read budget."""
    pairs = list(READOUT)
    for o in SCOPES:
        for a, b in INCREMENTS:
            pairs.extend([(name(a, o), name(b, o)), (name(o, a), name(o, b))])
        for w in SCOPES:
            pairs.append((o+"_late", name(w, o)))
    return list(dict.fromkeys(pairs))


def _inspect(
    meta: dict, item: dict, ref: dict, past: dict, bills: list, stages: list,
) -> dict:
    if (any(item[k] != ref[k] for k in TAGS) or item["weight"] != .60 or item["k"] != (meta["n"]+3)//4
            or item["hashes"]["raw"] != item["raw_hash"] or set(item["hashes"]) != set(ARMS)
            or item["hashes"]["p25_prior"] != item["raw_hash"]
            or item["hashes"]["p100_prior"] != ref["hashes"]["prior"]):
        raise ValueError("Unmatched main context or dosage")
    if any(item[k] != past[k] for k in ("assigned", "code", "k", "trial", "seed", "folds", "raw_hash")):
        raise ValueError("Changed historical support, trial or code")
    out = dict(**meta, **{k: item[k] for k in TAGS}, **_values(item["metrics"], ARMS),
               raw_flops=item["neural"] + item["selection"], direct_weight=item["weight"])
    out.update({k+"_hash_logits": h for k, h in item["hashes"].items()})
    billed = {}
    for p, n in zip(SCOPES, (item["k"], (meta["n"]+1)//2, meta["n"]), strict=True):
        d = item["doses"][p]
        if (d["limit"] != n or len(d["splits"]) != 2 or sum(g["recv"] for g in d["splits"]) != item["k"]
                or any(g["recv"] + g["fit"] + g["cal"] != n for g in d["splits"])
                or any(d[k] != past["scopes"][p][k] for k in ("limit", "scope", "trees", "splits"))
                or item["hashes"][p+"_direct"] != d["direct"] or len(d["trace"]) != 1 + int(meta["c"] > 10)
                or len(d["evidence"]) != 64 or len(d["write"]) != len(d["trace"])):
            raise ValueError(("Changed readout or folds", p))
        if p == "p25" and d["scope"] != item["assigned"]:
            raise ValueError("Quarter dose saw extra rows")
        for k in ("scope", "limit", "evidence", "direct"):
            out[p+"_"+k] = d[k]
        for k in ("before", "shift", "update", "changed"):
            out[p+"_"+k] = "|".join(x[k] for x in d["trace"])
        for j, fold in enumerate(d["splits"]):
            for k, v in fold.items():
                out[f"{p}_{j}_{k}"] = v
        account = _memory(stages, bills, out, p, d["costs"], d["write"], [d["trees"]], item["selection"])
        billed[p] = account
        out[p+"_prior_flops"] = out["raw_flops"]
        out[p+"_direct_flops"] = account["late"] - item["neural"]
        out[p+"_write_flops"] = account["proposed"]
        out[p+"_late_flops"] = account["late"]
        out[p+"_proposed_flops"] = account["proposed"]
        out[p+"_extended"] = account["extended"]
    for k in CROSS:
        w, o = ("p"+q[1:] for q in k.split("_"))
        # Two different reader populations, one selection and one written native pass.
        out[k+"_flops"] = billed[w]["proposed"] + billed[o]["read"]
    return out


def collect(partial: bool) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate the paired cells, historical doses, and separate main study."""
    records, bills, stages = [], [], []
    for idx in range(1340):
        path = OUT / f"{idx}.json"
        if partial and not path.exists():
            continue
        item = json.loads(path.read_text())
        ref = json.loads((PRIMARY / path.name).read_text())
        past = json.loads((BASE / "ratios" / path.name).read_text())
        meta = item["meta"]
        if (meta != ref["meta"] or meta != past["meta"] or idx != meta["idx"]
                or [r["trial"] for r in item["rows"]] != list(SEEDS)):
            raise ValueError("Changed split or trials")
        for row, r, p in zip(item["rows"], ref["rows"], past["rows"], strict=True):
            records.append(_inspect(meta, row, r, p, bills, stages))
    frame = pd.DataFrame(records)
    if not len(frame):
        raise ValueError("No data")
    if not partial:
        names = [f"{a}_{m}" for a in PREVIOUS for m in (*METRICS, "flops")]
        main = pd.read_csv(PRIMARY / "report" / "draws.csv", dtype={"split": str}, usecols=JOIN+names)
        frame = frame.merge(main, on=JOIN, validate="1:1")
        if len(frame) != 4020 or frame.row_key.nunique() != 1340:
            raise ValueError("Incomplete dose panel")
    if not np.isfinite(frame.select_dtypes("number")).all().all():
        raise ValueError("Nonfinite budget data")
    return frame, pd.DataFrame(bills), pd.DataFrame(stages)


# ---- Equal table weights and exactly the same primary metrics as the main report
def main() -> None:
    """Publish only fully validated sets. Partial mode prints counts only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    draws, bills, stages = collect(args.audit_only)
    print("verified", len(draws), flush=True)
    if args.audit_only:
        return
    if args.out is None:
        parser.error("--out is required")
    splits, tables = reduce_draws(draws)
    stable = [(p+"_late", p+"_proposed") for p in SCOPES]
    stable += [(a+"_proposed", b+"_proposed") for a, b in INCREMENTS]
    stable += [(name(a, "p100"), name(b, "p100")) for a, b in INCREMENTS]
    results = dict(draws=draws, bills=bills, stages=stages, splits=splits, tables=tables,
                   summary=summary(tables, PREVIOUS+ARMS), paired=compare(tables, contrasts()),
                   resources=resources(bills, tables))
    results["stability"], results["persistence"] = stability(draws, splits, stable)
    results["increments"], results["by_table"] = increments(tables)
    args.out.mkdir(exist_ok=False)
    for key, frame in results.items():
        frame.to_csv(args.out / f"{key}.csv", index=False)
    with (args.out / "checksums.txt").open("x") as file:
        for path in [*sorted(args.out.glob("*.csv")), PRIMARY / "report" / "draws.csv",
                     *sorted(OUT.glob("*.json"))]:
            file.write(f"{digest(path)}  {path}\n")
    print("complete", flush=True)


if __name__ == "__main__":
    main()
