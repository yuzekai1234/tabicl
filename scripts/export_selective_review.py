"""Audit completed fixed-budget results and export compact review tables. No inference.

On A800, after producing the ledgers listed in docs/selective_review_protocol.md:

    python scripts/export_selective_review.py --out review_339

This reads existing data only. No method selection across tables or seeds.
Controls and experiments with different denominators retain independent IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from eval_selective import RESULTS


# ---- A small set of named contrasts from each complete, immutable grid
CKPT = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
TABLE = ["run", "suite", "band", "dataset", "divisor", "arm"]
DIM = ["n", "q", "d", "columns", "c", "slots", "actual_k", "splits", "seeds"]
SCORES = [
    "auc", "logloss", "ref_auc", "ref_logloss", "d_auc", "d_logloss", "stratified_auc", "stratified_ll",
    "subset_auc", "subset_ll", "count_auc", "count_ll", "late_auc", "late_ll", "input_auc", "input_ll",
    "enhanced_auc", "enhanced_ll", "union_auc", "union_ll", "shallow_auc", "shallow_logloss", "min_draw", "max_draw",
    "covered_ratio", "neural_ratio", "plus_solve_ratio", "plus_aux_scalar_ratio", "covered", "ref_covered",
    "prior_tv", "oof_ll", "select_global_2", "select_tree_2", "select_local_2", "select_all_2",
]
COSTS = [
    "support_states", "query_states", "support_pairs", "query_pairs", "pairs_ratio", "tf_col", "tf_row", "tf_icl",
    *[f"{part}_{item}" for part in ("col", "row", "icl")
      for item in ("q", "kv", "out", "qk", "av", "ffn", "scale")],
    "col_stem", "col_label", "icl_label", "decoder", "neural", "aux_support", "aux_query",
    *[f"{part}_matmul" for part in ("select", "prepare", "metric", "index", "tree", "support", "calibrate",
                                 "write", "query", "project", "output")],
    "aux_matmul", "aux_solve", "aux_scalar", "aux_special_items", "aux_softmax_items", "aux_gather_items",
    "aux_scatter_items", "aux_sort_items", "aux_topk_items", "aux_search_keys", "aux_unique_items",
    "aux_trees", "aux_tree_routes", "aux_hist_visits", "aux_thresholds", "aux_ivf_rows", "aux_centroid_scores",
    "aux_list_slots", "aux_packed_slots", "aux_search_mm", "aux_pad_flops", "aux_tail_bound",
    "ivf_unpacked_low", "ivf_unpacked_high", "covered", "ref_covered", "covered_ratio", "plus_solve", "plus_aux_scalar",
]
WIDE = "stratified subset count union_late union_resolution_input union_resolution union_full"
NEW = "stratified subset count union_resolution both_resolution sparse_late sparse_resolution_input sparse_resolution sparse_full"
SCOPES = {
    **{f"324_{tag}": WIDE + " base_resolution pair_variance" for tag in ("again", "dev", "uci", "extend")},
    **{f"334_{tag}": NEW for tag in ("again", "dev", "transfer", "shift", "forex")},
    "336_calendar": NEW + " union_late both_late",
    "331_gate": "subset count base_resolution base_late base_safe union_resolution union_guard union_late",
    "331_ablations": "pair_resolution moment_resolution notree_resolution retrieve_resolution tree_resolution "
                     "globalonly_resolution novote_resolution",
    "333_budget": "subset count union_resolution fourth_resolution third_resolution fourth_late fourth_full "
                  "fourth_resolution_input few_resolution half_resolution shuffle_resolution",
    "333_connections": "second_resolution third_resolution fourth_resolution linear_resolution alone_resolution",
    "324_budget": "subset orbit_resolution visible_resolution scrambled_resolution orbit_late orbit_full",
    "333_poker": "subset union_resolution both_resolution fourth_resolution orbit_resolution visible_resolution",
    "324_orbits": "union_resolution orbit_resolution visible_resolution scrambled_resolution rules_resolution",
    **{f"337_{tag}": "sparse_late sparse_full sparse_resolution" for tag in ("frontier", "forex", "dev", "shift")},
}
SCOPES["337_frontier"] += " fourth_late fourth_full fourth_resolution"
EXTRAS = ("333_repeat", "324_relation")
CURVE = re.compile(r"^(original_)?(prob|logit)_(\d+)_auc$")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(run: str, proofs: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = RESULTS / ("flops_" + run)
    proof = json.loads((folder / "proof.json").read_text())
    args = proof["args"]
    if args["name"] != "a" + run or proof["hashes"][args["ckpt"]] != CKPT:
        raise ValueError(f"Model or experiment mismatch {run}")
    source = RESULTS / args["name"]
    if {f.name for f in source.glob("bill_*.jsonl")} != set(proof["data"]):
        raise ValueError(f"Unexpected ledger file set {run}")
    for filename, value in proof["data"].items():
        if _sha(source / filename) != value:
            raise ValueError(f"Changed raw ledger {run} {filename}")
    rows = pd.read_csv(folder / "tables.csv")
    draws = pd.read_csv(folder / "draws.csv", low_memory=False)
    raw_cols = ["row_key", "trial", "divisor", "arm"]
    selected = draws.loc[~draws.arm.str.endswith("_full") & draws.arm.ne("stratified")]
    if (draws.duplicated(raw_cols).any() or not (selected.assigned == selected.partition).all()
            or not np.allclose(100. * (draws.auc - draws.ref_auc), draws.d_auc)
            or not np.allclose(draws.logloss - draws.ref_logloss, draws.d_logloss)
            or not (draws.support_states == 12 * draws.slots).all()
            or not (draws.query_states == 12 * draws.q).all()
            or not (draws.neural + draws.aux_matmul == draws.covered).all()
            or not (draws.aux_support + draws.aux_query == draws.aux_matmul).all()
            or not np.allclose(draws.covered / draws.ref_covered, draws.covered_ratio)):
        raise ValueError(f"Invalid row, pairing or matrix work {run}")
    rows["run"] = draws["run"] = run
    proofs.append(dict(run=run, collection=args["collection"], script=Path(args["file"]).name, parts=len(proof["data"]),
                       predictions=len(draws) + draws.row_key.nunique(), seeds=" ".join(map(str, args["seeds"])),
                       profiles=" ".join(map(str, args["profiles"])), kinds=" ".join(args["kinds"]),
                       rules=" ".join(args["rules"]), names=" ".join(args["names"]),
                       proof_sha256=_sha(folder / "proof.json"), tables_sha256=_sha(folder / "tables.csv"),
                       draws_sha256=_sha(folder / "draws.csv"), torch=proof["torch"]))
    return rows, draws


# ---- Only combine identical arms on disjoint seed sets from the same original split
def _combine(
    draws: pd.DataFrame, runs: list[str], name: str, dataset: str, arms: str, seeds: set[int],
) -> pd.DataFrame:
    x = draws.loc[draws.run.isin(runs) & draws.dataset.eq(dataset) & draws.arm.isin(arms.split())].copy()
    if (x.row_key.nunique() != 1 or x.divisor.ne(4).any() or set(x.trial) != seeds
            or len(x) != len(seeds) * len(arms.split()) or x.duplicated(["arm", "trial"]).any()
            or x.groupby("trial").partition.nunique().max() != 1):
        raise ValueError("Invalid combined supports")
    x["run"] = name
    agg = x.groupby(TABLE)
    av = agg.mean(numeric_only=True)
    av["min_draw"], av["max_draw"] = agg.d_auc.min(), agg.d_auc.max()
    av["splits"], av["seeds"] = 1, len(seeds)
    return av.reset_index()


def _curves(tables: pd.DataFrame) -> pd.DataFrame:
    result = []
    for record in tables[tables.run.str.startswith("337_")].to_dict("records"):
        for label, val in record.items():
            match = CURVE.fullmatch(label)
            if match is None or pd.isna(val):
                continue
            ll = record[label[:-3] + "logloss"]
            if not match[1] and match[2] == "logit" and match[3] == "25":
                if not (np.isclose(val, record["auc"]) and np.isclose(ll, record["logloss"])):
                    raise ValueError("Curve disagrees with raw prediction")
            fields = {k: record[k] for k in TABLE}
            baseline = "full_output_only" if match[1] else (
                "full_write" if record["arm"].endswith("_full") else
                "k_output_only" if record["arm"].endswith("_late") else "k_write"
            )
            result.append(dict(**fields, path=baseline, mix=match[2], shallow_percent=int(match[3]),
                               auc=val, logloss=ll, d_auc=100 * (val - record["ref_auc"]),
                               d_logloss=ll - record["ref_logloss"]))
    return pd.DataFrame(result)


def _summary(tables: pd.DataFrame) -> pd.DataFrame:
    keys = ["run", "suite", "band", "divisor", "arm"]
    rows = []
    for key, group in tables.groupby(keys):
        if group.dataset.duplicated().any():
            raise ValueError("Duplicate table")
        delta = group.d_auc
        data = group[SCORES].mean().to_dict()
        rows.append({**dict(zip(keys, key)), "tables": len(group), "wins": int((delta > 0).sum()),
                     "ll_wins": int((group.d_logloss < 0).sum()), "median": delta.median(),
                     "worst_dataset": group.loc[delta.idxmin(), "dataset"], "worst": delta.min(),
                     "drop_best": delta.sort_values().iloc[:-1].mean(),
                     "wins_subset": int((group.subset_auc > 0.).sum()),
                     "wins_late": int((group.late_auc > 0.).sum()) if group.late_auc.notna().all() else None,
                     **data})
    return pd.DataFrame(rows)


def _locked() -> pd.DataFrame:
    rows = []
    for folder, tag in (("external_286", "bareresolution25"), ("external_303", "barepairvariance25")):
        data = pd.read_csv(RESULTS / folder / "tables.csv")
        frame = data[(data.reference == "full") & (data.point == tag)].copy()
        frame["run"] = folder
        if len(frame) != (7 if folder == "external_286" else 6):
            raise ValueError("Prior evaluation roster changed")
        rows.append(frame)
    return pd.concat(rows)[["run", "suite", "dataset", "band", "point", "reference", "n", "q", "seeds", "auc",
                            "ref_auc", "logloss", "ref_logloss", "d_auc", "d_logloss", "cold_ms", "ref_cold_ms"]]


def main() -> None:
    """Export the compact publication copy without modifying existing results."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if not re.fullmatch(r"[a-z0-9_]+", args.out):
        p.error("Fresh, simple destination required")
    rows, paired, proofs = [], [], []
    for run in [*SCOPES, *EXTRAS]:
        tables, draws = _read(run, proofs)
        if run in SCOPES:
            arms = SCOPES[run].split()
            chosen = tables[tables.arm.isin(arms)]
            if set(chosen.arm) != set(arms):
                raise ValueError("Missing arm in " + run)
            rows.append(chosen)
        paired.append(draws)
    all_draws = pd.concat(paired, ignore_index=True)
    # Cross-run matching allows repeated comparisons without reusing a different draw.
    same = all_draws.groupby(["row_key", "divisor", "trial"])
    if same.partition.nunique().max() != 1 or same.ref_covered.nunique().max() != 1:
        raise ValueError("Different K partition or full denominator for the same trial")
    rows.append(_combine(
        all_draws, ["333_connections", "333_repeat"], "connect8", "Connect4",
        "stratified subset count union_resolution third_resolution fourth_late fourth_resolution_input "
        "fourth_resolution fourth_full few_resolution half_resolution shuffle_resolution both_resolution",
        {17, 71, 209, 312, 873, 1367, 2671, 9763},
    ))
    rows.append(_combine(
        all_draws, ["324_relation", "324_orbits"], "poker3", "PokerHand",
        "stratified subset count union_resolution orbit_late orbit_resolution orbit_resolution_input "
        "orbit_full visible_resolution scrambled_resolution rules_resolution",
        {17, 71, 209},
    ))
    table = pd.concat(rows, ignore_index=True)
    if table.duplicated(TABLE).any():
        raise ValueError("Ambiguous bill")
    sort = TABLE
    table = table.sort_values(sort)
    summary = _summary(table)
    src = ["334_forex", "336_calendar", "333_connections", "333_repeat", "324_relation", "324_orbits"]
    arms = ["sparse_resolution", "sparse_late", "fourth_resolution", "orbit_resolution"]
    controls = all_draws[all_draws.run.isin(src) & all_draws.arm.isin(arms)]
    fields = TABLE + ["trial", "split", "row_key", "partition", "assigned", "n", "q", "slots",
                      "auc", "logloss", "ref_auc", "ref_logloss", "d_auc", "d_logloss", "subset_auc", "subset_ll",
                      "late_auc", "late_ll", "covered", "ref_covered", "covered_ratio"]
    outputs = dict(tables=table[TABLE + DIM + SCORES], flops=table[TABLE + DIM + COSTS], summary=summary,
                   proofs=pd.DataFrame(proofs), curves=_curves(table), draws=controls[fields], locked=_locked())
    target = RESULTS / args.out
    target.mkdir(exist_ok=False)
    for name, frame in outputs.items():
        frame.to_csv(target / f"selective_review_{name}.csv", mode="x", index=False, float_format="%.15g")
        print(name, len(frame))
    print(len(proofs), "verified runs,", sum(x["predictions"] for x in proofs), "ledger records")


if __name__ == "__main__":
    main()
