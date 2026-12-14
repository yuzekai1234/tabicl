"""Measure the unchanged quarter reader's lower size boundary on 4097-8192 supports.

    python scripts/study_selective_boundary.py --name a238 --devices 2 3
    python scripts/study_selective_boundary.py --name a238 --devices 2 3 --execute
    python scripts/study_selective_boundary.py --name a238 --summary boundary_238

Use the plan command first. Spawn an A800 tmux session for --execute.
Exclude development-linked tables from all estimates. Retain the original
records and publish the list of exclusions with their reason.
"""

from __future__ import annotations

import argparse
import json
import re

import pandas as pd

import queue_selective_transfer as queue
import summarize_selective_scale as scale


# ---- One narrow band immediately below the original independent study
SUITES = ("tabarena", "talent")
SEEDS = [17, 71, 209]
FULL = "t1_codes_first/1/0"
PLUS = "t1_codesfold_first/1/0"
STOCK = "dense/1/0"
PAIRED = "a1_sample_codespaired_4096_first/1/"
QUARTER = PAIRED + "f25"
LATE = "a1_sample_codespairedbase_4096_first/1/f25"
CUT = "a1_sample_codescut_4096_first/1/f25"
COUNT = "a1_sample_codescount_4096_first/1/f25"
PLAIN = "t1_codessample_first/1/f25"
POINTS = [STOCK, FULL, PLUS, PLAIN, CUT, COUNT, LATE, QUARTER, PAIRED + "bp1250", PAIRED + "f50"]
REFS = [FULL, STOCK, PLUS, LATE, PLAIN, COUNT, CUT]
BAND = "short/4097/8192"


def _execute(args: argparse.Namespace) -> None:
    """Dispatch the registered complete suite grids using the same workers."""
    settings = argparse.Namespace(
        name=args.name, devices=args.devices, sample_seeds=SEEDS, suites=list(SUITES),
        cases=[BAND], mode="amp", points=POINTS, timed=True, repeats=3, preloaded=False,
    )
    tasks = queue._cases(settings)
    if len(tasks) != 29 or any(not 4097 <= task[-1] <= 8192 for task in tasks):
        raise ValueError("Unexpected short band")
    print("Scheduled", len(tasks), "tables and", len(POINTS), "methods per seed", flush=True)
    if args.execute:
        raise SystemExit(queue._execute(settings, tasks))


# ---- Hash and provenance checks
def _audit(rows: pd.DataFrame) -> None:
    """Confirm a common ordered quarter for the write, read, shift and matched partition."""
    same = rows.loc[rows.point.isin([QUARTER, LATE, PLUS, CUT, COUNT])]
    if (not len(same) or not same.selection_sha.astype(str).str.fullmatch("[0-9a-f]{64}").all()
            or not same.groupby(scale.KEYS).selection_sha.nunique().eq(1).all()
            or not same.groupby(scale.KEYS).size().eq(5).all()
            or not rows.contexts.eq(1).all() or not rows.probes.eq(0).all()):
        raise ValueError("Missing quarter identity or excess context count")
    selected = same[same.point != PLUS]
    if (not selected.support_slots.eq((selected.n + 3) // 4).all()
            or not same[same.point == PLUS].support_slots.eq(same[same.point == PLUS].n).all()):
        raise ValueError("Incorrect observed slot budget")


def _exclude(rows: pd.DataFrame, catalog: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = ["suite", "dataset"]
    audit = rows[key].drop_duplicates().merge(catalog[key + ["dev_link"]], on=key, how="left", validate="one_to_one")
    if audit.dev_link.isna().any() or not pd.api.types.is_bool_dtype(audit.dev_link):
        raise ValueError("Unknown provenance")
    keep = audit[~audit.dev_link][key]
    return rows.merge(keep, on=key, validate="many_to_one"), audit


def _report(name: str, destination: str) -> None:
    frames, headers = zip(*(scale._read(f"{name}_short_{suite}") for suite in SUITES))
    for h in headers:
        cfg = h["args"]
        if (h["hashes"] != headers[0]["hashes"] or cfg["points"] != POINTS or cfg["sample_seeds"] != SEEDS
                or cfg["modes"] != ["amp"] or cfg["seed"] != 42 or cfg["repeats"] != 3
                or cfg["min_train"] != 4097 or cfg["max_native"] != 8192 or cfg["preloaded"]
                or not cfg["timed"] or cfg["train_cap"] or cfg["query_cap"]):
            raise ValueError("Mixed protocol")
    raw = pd.concat(frames, ignore_index=True)
    _audit(raw)
    catalog = pd.read_csv(scale.RESULTS / queue.CATALOG / "tables.csv")
    rows, provenance = _exclude(raw, catalog)
    if (len(provenance) != 29 or provenance.dev_link.sum() != 1
            or rows.loc[rows.strict_source, "family"].nunique() != 20
            or len(rows) != 42 * len(SEEDS) * len(POINTS)):
        raise ValueError("Short source count or split count changed")
    # Retain an identically timed seed panel for direct comparison with the primary trial.
    out = scale.RESULTS / destination
    out.mkdir(exist_ok=False)
    provenance.to_csv(out / "provenance.csv", index=False, mode="x")
    for label, data in (("", rows), ("_17", rows[rows.sample_seed == SEEDS[0]])):
        pairs = scale._pairs(data, REFS)
        tables = scale._tables(pairs)
        summary = scale._summarize(tables, 20000)
        for tag, frame in (("pairs", pairs), ("tables", tables), ("summary", summary)):
            frame.to_csv(out / f"{tag}{label}.csv", index=False, mode="x")
    (out / "inputs.json").write_text(json.dumps(headers, indent=2))
    print("Checked", len(raw), "seed-level measurements before exclusions")


def main() -> None:
    """Preflight, execute or summarize without changing the selection rule."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--devices", type=int, nargs="+", choices=range(8), default=[0])
    p.add_argument("--execute", action="store_true")
    p.add_argument("--summary")
    args = p.parse_args()
    if (not all(re.fullmatch("[a-zA-Z0-9_-]+", s) for s in (args.name, args.summary or args.name))
            or (args.execute and args.summary)):
        p.error("Use a fresh name and only one action")
    if args.summary:
        _report(args.name, args.summary)
    else:
        _execute(args)


if __name__ == "__main__":
    main()
