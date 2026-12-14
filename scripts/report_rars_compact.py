"""Report the predeclared pooled-calibration supplement separately from the official main run.

    python scripts/report_rars_compact.py --out results/value/compact/report
    python scripts/report_rars_compact.py --audit-only

Every treatment and its own direct control use identical readout and decoder.
See docs/rars_value_extension.md. No supplementary arm can replace the locked one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from _rars_value_ledger import CHARGES, KEYS, METRICS, SEEDS, TREE, _values
from report_rars_value import ROOT, compare, reduce_draws, resources, stability, summary

TAGS = ("compact", "lean", "nonparametric", "forest", "without_shell", "plain")
ARMS = ("direct", "write", "late", "proposed", "late65", "proposed65")
DIAGNOSTICS = ("common", "factor", "norm", "shuffled")
EXPECTED_WIDTHS = dict(zip(TAGS, (5, 4, 4, 5, 5, 7)))
MAIN = ("full", "v2", "raw", "prior", "late", "proposed", "cat_late", "cat_proposed")
SECONDARY = tuple(f"{t}_{a}" for t in TAGS for a in ARMS) + tuple("compact_"+x for x in DIAGNOSTICS)


# ---- Validate the nested estimation costs
def _costs(meta: dict, draw: dict, tag: str) -> dict:
    selected = {}
    stages = draw["stages"]
    for which in ("whole", "active", "fold0", "fold1", "fold2"):
        for kind in ("base", "metric", "kernel", "shell", "trees"):
            key = f"{which}_{kind}"
            if (tag in ("plain", "without_shell") and kind == "shell" or
                    tag == "nonparametric" and kind == "trees" or tag == "lean" and kind == "kernel"):
                continue
            selected[key] = stages[key]
    selected["calibrate"] = stages[tag]
    msg = draw[tag]["write"]
    trees = () if tag == "nonparametric" else (("boost", "extra") if tag == "forest" else ("boost",))
    work = {kind+"_"+k: sum(t[kind][k] for t in draw["trees"]) for kind in trees for k in TREE}
    if any(work[k+"_fits"] != 5 for k in trees):
        raise ValueError("Uncharged support fits")
    costs = {k: sum(t.get(k, 0) for t in (*selected.values(), *msg.values())) for k in CHARGES}
    read = sum(t.get("matmul", 0) for t in selected.values())
    delta = sum(t.get("matmul", 0) for t in msg.values())
    total = read + draw["selection"] + draw["neural"] + delta
    costs["matmul"] += draw["selection"]
    if not delta or not read or costs["matmul"] + draw["neural"] != total:
        raise ValueError("Incorrect stage sum")
    identity = {key: meta[key] for key in ("suite", "dataset", "split", "idx")}
    return dict(**identity, trial=draw["trial"], variant=tag, read=read, write=delta,
                neural=draw["neural"], selection=draw["selection"], late=total-delta, proposed=total,
                extended=total+costs["solve"]+costs["eig_est"], **work, **costs)


def _check(meta: dict, main: dict, extra: dict) -> None:
    for key in ("seed", "trial", "k", "neural", "assigned", "folds", "code", "raw_hash"):
        if extra[key] != main[key]:
            raise ValueError(("Changed", meta["idx"], key))
    if main["metrics"]["raw"] != extra["metrics"]["raw"] or extra["selection"] != main["costs"]["bins"]["matmul"]:
        raise ValueError("Different native baseline or coreset expense")
    for tag in TAGS:
        stats = extra[tag]
        if stats["direct_weight"] != .60 or stats["auxiliary_weight"] != .65:
            raise ValueError("Different decoder")
        if (stats["groups"] != EXPECTED_WIDTHS[tag] or len(stats["field"]) != 64 or
                len(stats["output"]) != 64 or len(stats["write"]) != (1 if meta["c"] <= 10 else 2)):
            raise ValueError("Unexpected fitted scores")
    work = extra["trees"]
    for kind in ("boost", "extra"):
        for k in TREE:
            if sum(t[kind][k] for t in work) != main["cold"][kind][k] + main["trees"][kind][k]:
                raise ValueError(("Tree accounting mismatch", kind, k, meta["idx"]))


def _join_stable(
    root: Path, idx: int, meta: dict, archived: list[dict], issued: list[dict],
) -> list[dict]:
    secondary = json.loads((root / "fixed" / "stable" / f"{idx}.json").read_text())
    if secondary["meta"] != meta:
        raise ValueError(("Shifted inputs", idx))
    rows = []
    for base, other in zip(archived, secondary["rows"], strict=True):
        keys = ("trial", "seed", "assigned", "folds", "k", "code", "neural", "raw_hash", "selection", "trees")
        if any(base[k] != other[k] for k in keys) or other["matched"] != len(SECONDARY)+1:
            raise ValueError(("Unmatched fixed comparison", idx))
        item = dict(base, metrics=other["official"])
        for tag in TAGS:
            cert = other["certificates"][tag]
            if tag in ("plain", "without_shell"):
                if any(cert[k] != base[tag][k] for k in cert):
                    raise ValueError(("Unchanged family did not repeat", idx, tag))
            item[tag] = {**base[tag], **cert}
        if not other["drift"]["raw"]["exact"]:
            raise ValueError("Native prediction changed")
        for arm, changes in other["difference"].items():
            if any(abs(item["metrics"][arm][k] - base["metrics"][arm][k] - changes[k]) > 1.e-13 for k in METRICS):
                raise ValueError("Difference mismatch")
            row = {k: meta[k] for k in ("suite", "dataset", "idx", "split", "c", "n", "q")}
            family = next((t for t in TAGS if arm.startswith(t + "_")), None)
            field, output = True, True
            if family:
                field = item[family]["field"] == base[family]["field"]
                output = item[family]["output"] == base[family]["output"]
            issued.append(dict(**row, trial=base["trial"], arm=arm, assigned=base["assigned"], matched=other["matched"],
                               same_field=field, same_output=output, **other["drift"].get(arm, {}),
                               **{"diff_" + k: v for k, v in changes.items()}))
        rows.append(item)
    return rows


def collect(root: Path, partial: bool, *, ordered: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate input identity before generating any summary."""
    records, bills, changes = [], [], []
    for i in range(1340):
        src = root / "predict" / f"{i}.json"
        path = root / "compact" / "scores" / f"{i}.json"
        if partial and (not src.exists() or not path.exists()):
            continue
        if partial and ordered and not (root / "fixed" / "stable" / f"{i}.json").is_file():
            continue
        main, extra = [json.loads(p.read_text()) for p in (src, path)]
        meta = main["meta"]
        if meta != extra["meta"] or meta["idx"] != i or tuple(x["trial"] for x in extra["rows"]) != SEEDS:
            raise ValueError(("Wrong split", i))
        chosen = _join_stable(root, i, meta, extra["rows"], changes) if ordered else extra["rows"]
        for one, two in zip(main["rows"], chosen, strict=True):
            _check(meta, one, two)
            cert = dict(trial=one["trial"], seed=one["seed"], k=one["k"], assigned=one["assigned"],
                        code=one["code"], folds=one["folds"], raw_hash=one["raw_hash"])
            vals = _values(two["metrics"], ("raw", *SECONDARY))
            for key in METRICS:
                vals.pop("raw_" + key)
            for tag in TAGS:
                expense = _costs(meta, two, tag)
                bills.append(expense)
                for key in ("field", "output"):
                    cert[f"{tag}_{key}_hash"] = two[tag][key]
                vals[f"{tag}_extended"] = expense["extended"]
                for arm in ARMS + (DIAGNOSTICS if tag == "compact" else ()):
                    if arm == "direct":
                        cost = expense["matmul"] - expense["write"]
                    elif arm in ("late", "late65"):
                        cost = expense["late"]
                    else:
                        cost = expense["proposed"]
                    vals[f"{tag}_{arm}_flops"] = cost
            records.append(dict(**meta, **cert, **vals))
    if not partial and len(records) != 4020:
        raise ValueError("Insufficient coverage")
    return pd.DataFrame(records), pd.DataFrame(bills).fillna(0), pd.DataFrame(changes)


# ---- Report only after both corresponding experiments have finished
def main() -> None:
    """Lock row identity, seed, folds, costs, class codes and raw logits across all draws."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "results" / "value")
    parser.add_argument("--primary", type=Path, default=ROOT / "results" / "value" / "report")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--ordered", action="store_true", help="Complete replay of class and neighbor reductions")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    extra, bills, drift = collect(args.root, args.audit_only, ordered=args.ordered)
    print("Verified draws", len(extra))
    if args.audit_only:
        return
    if not args.out:
        parser.error("New output folder required")
    if args.ordered:
        if not (args.primary / "roundoff.csv").is_file():
            raise ValueError("Use the matching fixed-order main report")
    primary = pd.read_csv(args.primary / "draws.csv", dtype={"split": str})
    keys = [*KEYS, "idx", "trial", "seed", "k", "d", "features", "assigned", "folds", "code", "raw_hash"]
    fields = [f"{k}_{metric}" for k in MAIN for metric in (*METRICS, "flops")]
    draws = extra.merge(primary[keys + fields], on=keys, validate="1:1")
    if len(draws) != 4020:
        raise ValueError("Missing main trial")
    splits, tables = reduce_draws(draws)
    strong = [(f"{tag}_late", f"{tag}_proposed") for tag in TAGS]
    pairs = strong + [(f"{tag}_late65", f"{tag}_proposed65") for tag in TAGS]
    pairs += [(base, t + "_proposed") for t in TAGS for base in ("full", "proposed", "cat_proposed", "v2")]
    pairs += [(t + "_proposed", "compact_proposed") for t in TAGS if t != "compact"]
    pairs += [(t + "_late", "compact_late") for t in TAGS if t != "compact"]
    pairs += [(f"compact_{key}", "compact_proposed") for key in DIAGNOSTICS + ("late65", "write", "direct")]
    pairs += [("prior", t + "_write") for t in TAGS]
    pairs += [("plain_proposed", "without_shell_proposed"), ("plain_late", "without_shell_late")]
    stability_rows, persist = stability(draws, splits, strong + [("proposed", "compact_proposed")])
    items = dict(draws=draws, bills=bills, splits=splits, tables=tables, summary=summary(tables, MAIN+SECONDARY),
                 paired=compare(tables, pairs), resources=resources(bills, tables),
                 stability=stability_rows, persistence=persist)
    if args.ordered:
        items["roundoff"] = drift
    args.out.mkdir(exist_ok=False)
    for name, frame in items.items():
        frame.to_csv(args.out / f"{name}.csv", index=False)
    s = items["summary"]
    print(s[(s.band == "all") & s.arm.str.endswith(("late", "proposed"))].to_string(index=False))


if __name__ == "__main__":
    main()
