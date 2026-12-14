"""Validation and exact pass accounting for report_rars_value.py.

Only reads small JSON and CSV files. Raise on any difference in official split,
sample seed, paired context, label code, ordered receiver folds or cost totals.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["suite", "dataset", "split", "row_key", "n", "q", "c"]
METRICS = ("acc", "auc", "logloss")
SEEDS = (17, 71, 209)
SCOPES = ("p25", "p50", "p100")
FRONTIER = (50, 55, 65, 70, 75, 80)
MAIN = ("full", "full_sparse", "initial", "raw_legacy", "raw", "prior", "write", "direct", "late", "proposed",
        "common", "factor", "shuffled", "rotation", "reverse", "cat_prior", "cat_write", "cat_direct", "cat_late",
        "cat_proposed") + tuple(f"{arm}{w}" for w in FRONTIER for arm in ("late", "proposed"))
AUX = tuple(f"{p}_{arm}" for p in SCOPES for arm in ("prior", "write", "direct", "late", "proposed"))
EXTRA = ("original", "v1", "v2", "v2late")
CHARGES = ("matmul", "solve", "eig_est", "scalar", "special_items", "softmax_items", "search_keys", "sort_items",
           "gather_items", "scatter_items", "topk_items")
TREE = ("fits", "trees", "fit_rows_times_trees", "predict_routes", "predict_depth_bound")


# ---- Validate a complete or in-progress benchmark, never fill in missing splits
def manifest(folder: Path) -> pd.DataFrame:
    """Validate earlier official table and split identities before comparison."""
    ref = pd.read_csv(folder / "splits.csv", dtype={"split": str})
    if len(ref) != 1340 or ref.row_key.duplicated().any() or ref[KEYS].isna().any().any():
        raise ValueError("Incomplete or repeated reference")
    for suite, count, splits in [("tabarena", 38, {f"r{i}f{j}" for i in range(10) for j in range(3)}),
                                 ("talent", 200, {"0"})]:
        group = ref[ref.suite == suite].groupby("dataset")
        if len(group) != count or any(len(a) != len(splits) or set(a.split) != splits for _, a in group):
            raise ValueError("Reference is missing official splits")
    return ref.set_index("row_key", drop=False)


def _read(path: Path, ref: pd.DataFrame) -> tuple[dict, list[dict], pd.Series]:
    rec = json.loads(path.read_text())
    meta, rows = rec["meta"], rec["rows"]
    baseline = ref.loc[meta["row_key"]]
    if (meta["idx"] != int(path.stem) or any(meta[k] != baseline[k] for k in KEYS)
            or [r["trial"] for r in rows] != list(SEEDS)):
        raise ValueError(("Split mismatch", path))
    if len(set(r["seed"] for r in rows)) != 3 or len(set(r["code"] for r in rows)) != 1:
        raise ValueError("Changing label code or repeated draw seed")
    for r in rows:
        if (r["neural"] != baseline.subset_neural or r["k"] != (meta["n"] + 3) // 4 or
                r["k"] != baseline.subset_k or r["swaps"] < 0 or r["change"] > 0):
            raise ValueError(("Wrong active computation", meta, r["trial"]))
        if not all(len(r[k]) == 64 for k in ("assigned", "original_ids", "folds", "raw_hash", "code")):
            raise ValueError("Missing digest")
    return meta, rows, baseline


def _values(scores: dict, arms: tuple) -> dict:
    if set(arms) != set(scores):
        raise ValueError(("Wrong arms", set(arms).symmetric_difference(scores)))
    row = {}
    for arm in arms:
        item = scores[arm]
        if (set(item) != set(METRICS) or not 0 <= item["acc"] <= 1 or
                not 0 <= item["auc"] <= 1 or not np.isfinite(item["logloss"]) or item["logloss"] < 0):
            raise ValueError((arm, item))
        row.update({f"{arm}_{name}": item[name] for name in METRICS})
    return row


def _evidence(fields: dict, prefix: str, out: dict) -> None:
    if fields["weight"] != .60:
        raise ValueError("Unexpected fusion weight")
    for k in ("evidence", "output", "prior"):
        if len(fields[k]) != 64:
            raise ValueError("Missing likelihood certificate")
        out[f"{prefix}_{k}_hash"] = fields[k]


def _memory(
    stages: list, bills: list, link: dict, tag: str, observed: dict, write: dict, trees: list[dict], bins: int,
) -> dict:
    """Charge one alternative alone. Share arrays in memory, never discount a needed operation."""
    layers = {"bins": {"matmul": bins}, **observed, **write}
    if not bins or any(stage.get("matmul", 0) <= 0 for stage in layers.values()):
        raise ValueError(("Empty cost ledger", tag, layers))
    ident = {k: link[k] for k in ("suite", "dataset", "split", "idx", "trial")}
    for stage, record in layers.items():
        stages.append(dict(**ident, variant=tag, stage=stage, **{k: record.get(k, 0) for k in CHARGES}))
    trees_used = ("boost",) if tag == "cat" else ("boost", "extra")
    tree = {t + "_" + k: sum(count[t][k] for count in trees) for t in trees_used for k in TREE}
    if tag in ("both", "cat") and any(tree[t + "_fits"] != 5 for t in trees_used):
        raise ValueError("Did not count both populations and all cross-fits")
    if tag in SCOPES and any(tree[t + "_fits"] > 3 for t in trees_used):
        raise ValueError("Excess scoped estimators")
    total = {k: sum(x.get(k, 0) for x in layers.values()) for k in CHARGES}
    deep = link["neural"]
    delta = sum(x["matmul"] for x in write.values())
    mat = total["matmul"] + deep
    stats = dict(**ident, variant=tag, selection=bins, neural=deep, read=mat-deep-bins-delta, write=delta,
                 late=mat-delta, proposed=mat, extended=mat+total["solve"]+total["eig_est"], **total, **tree)
    bills.append(stats)
    return stats


def _main_data(
    link: dict, r: dict, base: pd.Series, bills: list[dict], stages: list[dict],
) -> None:
    """Include all required statistics in the direct control. Give no discount for unused recipient scores."""
    link.update(_values(r["metrics"], MAIN))
    if r["full_cost"] != base.full_neural or base.full_neural != base.full_flops:
        raise ValueError(("Original full cost discrepancy", link["dataset"], r["full_cost"], base.full_neural))
    link.update(full_flops=r["full_cost"], full_sparse_flops=r["full_cost"], initial_flops=r["neural"])
    # The historical paper arms used the original code and support. These are contextual references only.
    for arm, key in zip(EXTRA, ("subset", "ours", "proposed", "late")):
        for metric in (*METRICS, "flops"):
            link[f"{arm}_{metric}"] = base[f"{key}_{metric}"]
    for metric in METRICS:
        link["replay_" + metric] = link["full_" + metric] - base["full_" + metric]
    if link["c"] <= 10 and (r["metrics"]["raw_legacy"] != r["metrics"]["raw"]
                             or r["metrics"]["full_sparse"] != r["metrics"]["full"]):
        raise ValueError("Single native head changed")
    if r["both"]["prior"] != r["cat"]["prior"] or r["metrics"]["prior"] != r["metrics"]["cat_prior"]:
        raise ValueError("Tree ablation changed the shared native baseline")
    costs = r["costs"]
    bins = costs["bins"]["matmul"]
    link["selection"] = bins
    for arm in ("raw", "raw_legacy", "prior", "cat_prior"):
        link[arm + "_flops"] = r["neural"] + bins
    for tag, prefix in (("both", ""), ("cat", "cat_")):
        item = r[tag]
        _evidence(item, tag, link)
        keep = {k: costs[k] for k in ("whole", "metric", "active", "omitted", tag)}
        stats = _memory(stages, bills, link, tag, keep, item["write"], [r["cold"], r["trees"]], bins)
        link[prefix + "direct_flops"] = stats["matmul"] - stats["write"]
        link[prefix + "late_flops"] = stats["late"]
        link[prefix + "proposed_flops"] = stats["proposed"]
        link[prefix + "write_flops"] = stats["proposed"]
        link[prefix + "extended"] = stats["extended"]
    for w in FRONTIER:
        for name in ("late", "proposed"):
            link[f"{name}{w}_flops"] = link[f"{name}_flops"]
    for name in ("common", "factor", "shuffled", "rotation", "reverse"):
        link[name + "_flops"] = link["proposed_flops"]
    gram = np.asarray(r["both"]["gram"])
    if gram.shape != (3, 3) or not np.allclose(gram, gram.T) or not np.isfinite(gram).all():
        raise ValueError("Invalid unlabeled geometry diagnostic")
    energy = max(1.e-30, gram[0, 0])
    link["alpha"] = gram[0, 1] / max(1.e-30, gram[1, 1])
    link["linear_r2"] = gram[0, 1] * link["alpha"] / energy
    link["span_r2"] = (gram[0, 1:] @ np.linalg.pinv(gram[1:, 1:]) @ gram[1:, 0]) / energy
    for i in range(3):
        for j in range(i + 1):
            link[f"gram_{i}{j}"] = gram[i, j]


def _access_data(
    link: dict, r: dict, other: dict, bills: list[dict], stages: list[dict],
) -> None:
    """Verify the nested paper controls against the original main trial, including native cost and raw logits."""
    keys = ("trial", "seed", "assigned", "folds", "swaps", "change", "k", "original_ids", "code", "neural")
    if any(r[k] != other[k] for k in keys) or link["selection"] != other["bins"]:
        raise ValueError(("Scope changed a paired variable", link["idx"], link["trial"]))
    link["raw_repeated"] = int(r["raw_hash"] == other["raw_hash"])
    if not link["raw_repeated"] or r["metrics"]["raw"] != other["metrics"]["raw"]:
        raise ValueError(("Changed unmodified predictions", link["idx"], link["trial"]))
    results = other["metrics"]
    link.update(_values({k: x for k, x in results.items() if k != "raw"}, AUX))
    for tag, n in zip(SCOPES, (link["k"], (link["n"]+1)//2, link["n"])):
        item = other["scopes"][tag]
        _evidence(item, tag, link)
        folds = item["splits"]
        if (item["limit"] != n or len(folds) != 2 or sum(s["recv"] for s in folds) != link["k"]
                or any(s["fit"]+s["cal"]+s["recv"] != n for s in folds)):
            raise ValueError("Inconsistent scope contents")
        if tag == "p25" and item["scope"] != link["assigned"]:
            raise ValueError("Minimum visibility does not exactly equal A")
        if tag == "p100" and (item["prior"] != link["both_prior_hash"] or results["p100_prior"] != r["metrics"]["prior"]):
            raise ValueError("Changed prevalence under full visibility")
        link[tag + "_scope"] = item["scope"]
        link[tag + "_limit"] = n
        for i, record in enumerate(folds):
            for k, v in record.items():
                link[f"{tag}_{i}_{k}"] = v
        stats = _memory(stages, bills, link, tag, item["costs"], item["write"], [item["trees"]], other["bins"])
        link[tag + "_prior_flops"] = link["prior_flops"]
        link[tag + "_direct_flops"] = stats["matmul"] - stats["write"]
        link[tag + "_late_flops"] = stats["late"]
        link[tag + "_proposed_flops"] = stats["proposed"]
        link[tag + "_write_flops"] = stats["proposed"]
        link[tag + "_extended"] = stats["extended"]


def _official(link: dict, checked: dict, base: pd.Series) -> None:
    """Use the paper's exact softmax-before-permutation and digit product as the full denominator."""
    keys = (*KEYS, "idx", "features")
    if any(link[k] != checked[k] for k in keys) or link["full_flops"] != checked["full_cost"]:
        raise ValueError("Independent full pass used different inputs or cost")
    for name in METRICS:
        value = checked["product"][name]
        original = link[f"full_{name}"]
        if abs(checked["logit"][name] - original) > 1.e-10:
            raise ValueError(("Mismatch between two independent native passes", link["idx"], name))
        link["logits_full_" + name] = original
        link["full_" + name] = value
        link["replay_" + name] = value - base[f"full_{name}"]
        if link["c"] <= 10:
            link["full_sparse_" + name] = value
    for k in ("max_change", "max_margin", "mismatch", "novel"):
        link["review_" + k] = checked[k]


def collect(
    root: Path, history: Path, paired: bool = True, partial: bool = False, check_full: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Validate every split before averaging or displaying benchmark results."""
    reference = manifest(history)
    draws, stages, bills = [], [], []
    for i in range(1340):
        path, aux = root / "predict" / f"{i}.json", root / "ratios" / f"{i}.json"
        original = root / "original" / f"{i}.json"
        if partial and (not path.exists() or (paired and not aux.exists()) or (check_full and not original.exists())):
            continue
        meta, rows, base = _read(path, reference)
        if check_full:
            checked = json.loads(original.read_text())
        if paired:
            other, access, _ = _read(aux, reference)
            if other != meta:
                raise ValueError(("Different inputs", i))
        for j, r in enumerate(rows):
            keys = ("trial", "seed", "k", "assigned", "folds", "code", "original_ids", "raw_hash", "initial_hash",
                    "neural", "swaps", "change")
            link = dict(**meta, **{k: r[k] for k in keys})
            _main_data(link, r, base, bills, stages)
            if check_full:
                _official(link, checked, base)
            if paired:
                _access_data(link, r, access[j], bills, stages)
            draws.append(link)
    frame = pd.DataFrame(draws)
    if frame.empty or frame.duplicated(["row_key", "trial"]).any():
        raise ValueError("Missing or duplicate trial")
    if not partial and (len(frame) != 4020 or set(frame.row_key) != set(reference.index)):
        raise ValueError("Wrong split coverage")
    if not np.isfinite(frame.select_dtypes("number")).all().all():
        raise ValueError("Nonfinite metric or account")
    return frame.sort_values(KEYS+["trial"]), pd.DataFrame(bills).fillna(0), pd.DataFrame(stages)


def digest(path: Path) -> str:
    """Provide a source or results fingerprint."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()
