"""Validate the row-level operation bills emitted by study_selective_flops.

Use via report_selective_flops.py. Only model shape summaries are needed.
Dense contractions, lower-order arithmetic, solver estimates and operations
outside the FLOP convention are kept in distinct columns.
"""

from __future__ import annotations

from collections import Counter
import math

from _selective_neural_flops import AttentionSpec, NeuralSpec, STAGES
from _selective_shallow_flops import MATRICES, STAGES as READER_STAGES


# ---- Independently reconstruct measured dense operations from serialized shapes
def architecture(meta: dict) -> NeuralSpec:
    """Decode the model description from the per-table manifest."""
    args = meta.copy()
    args["col"] = tuple((i, AttentionSpec(**a), AttentionSpec(**b)) for i, a, b in args["col"])
    for name in ("row", "icl"):
        args[name] = tuple(AttentionSpec(**b) for b in args[name])
    return NeuralSpec(**args)


def _neural(events: list, bill: dict) -> None:
    expected = Counter(bill)
    actual = Counter()
    for part in STAGES:
        expected[part + "_in"] = expected.pop(part + "_q") + expected.pop(part + "_kv")
    for key, *sizes, times in events:
        if min(times, *sizes) < 1:
            raise ValueError("Empty operator")
        if key.endswith("_attn"):
            stage = key.split("_")[0]
            for suffix in ("_qk", "_av"):
                actual[stage + suffix] += times * 2 * math.prod(sizes)
        else:
            actual[key] += times * 2 * math.prod(sizes)
    if actual != expected:
        raise ValueError("Serialized model operation mismatch")


def _reader(bill: dict) -> Counter:
    if not set(bill["stages"]) <= set(READER_STAGES):
        raise ValueError("Unknown stage")
    result = Counter()
    for stage, items in bill["stages"].items():
        measured = Counter(items)
        product = 0
        solve = 0
        for name, left, right, out, times in bill["shapes"].get(stage, []):
            if name in MATRICES:
                if not left or not right or times < 1:
                    raise ValueError("Invalid contraction")
                product += times * 2 * math.prod(out) * left[-1]
            elif "solve" in name or "cholesky" in name:
                size, rhs = left[-1], right[0]
                if "cholesky" in name:
                    work = size ** 3 / 3
                elif "triangular" in name:
                    work = size ** 2 * rhs
                else:
                    work = (2 * size ** 3) / 3 + 2 * size ** 2 * rhs
                solve += times * round(math.prod(left[:-2]) * work)
            else:
                raise ValueError("Unaccounted linear algebra: " + name)
        if (measured["matmul"] != product or measured["solve"] != solve
                or measured["search_mm"] > product or min([0, *items.values()]) < 0):
            raise ValueError("Reader shape discrepancy")
        result.update(measured)
    if result != Counter(bill["total"]):
        raise ValueError("Incomplete stage ledger")
    return result


# ---- Standard flattened columns for a single one-view measurement
COSTS = ("matmul", "solve", "scalar", "special_items", "softmax_items", "gather_items", "scatter_items",
         "sort_items", "topk_items", "search_keys", "unique_items", "trees", "tree_routes", "hist_visits",
         "thresholds", "ivf_rows", "centroid_scores", "list_slots", "packed_slots", "search_mm",
         "pad_flops", "tail_bound")


def audit(row: dict, arch: NeuralSpec) -> dict:
    """Check support count, calls, architecture and FLOPs independently for each arm."""
    data = row.copy()
    k, n, q, d = row["slots"], row["n"], row["q"], row["columns"]
    active = math.ceil(n / row["divisor"])
    restored = row["arm"].endswith("_full")
    if (k != (n if restored else active) or not (0 < k <= n) or q < 1 or d < 1
            or not (2 <= row["c"] <= 10) or len(row["assigned"]) != 64):
        raise ValueError("Unexpected deep budget")
    ledger = data.pop("trace")
    charges = dict(calls=1, support=k, summary=0, query=q, pairs=k * k, query_pairs=k * q)
    if len(arch.icl) != 12 or any(ledger[tag] != [v] * len(arch.icl) for tag, v in charges.items()):
        raise ValueError("Unbilled view or missing states")
    net = data.pop("neural")
    if arch.count(k, q, d) != net:
        raise ValueError("Wrong cost for model shapes")
    _neural(data.pop("neural_shapes"), net)
    reader = data.pop("reader")
    total = _reader(reader)
    stages = reader["stages"]
    if total["matmul"] < total["pad_flops"] + total["tail_bound"]:
        raise ValueError("Negative logical billing")
    if total["trees"]:
        trees = total["trees"]
        if (total["ivf_rows"] != active + q or trees != 32
                or total["tree_routes"] != trees * 8 * (n + q)
                or stages["tree"]["softmax_items"] != trees * (n - active) * row["c"]):
            raise ValueError("Missing or duplicated tree steps or lookup rows")
    if row["arm"] in ("full", "subset", "stratified") and (total["matmul"] or total["trees"]):
        raise ValueError("Unexpected side computation")
    data.update(net)
    for name in STAGES:
        data["tf_" + name] = sum(v for key, v in net.items() if key.startswith(name + "_"))
    data["neural"] = sum(net.values())
    data["groups"] = arch.groups(d)
    data["support_states"] = sum(ledger["support"])
    data["query_states"] = sum(ledger["query"])
    data["support_pairs"] = sum(ledger["pairs"])
    data["query_pairs"] = sum(ledger["query_pairs"])
    data["actual_k"] = k / n
    data["states_ratio"] = (k + q) / (n + q)
    data["pairs_ratio"] = k * (k + q) / (n * (n + q))
    data.update({"aux_" + key: total[key] for key in COSTS})
    for name in READER_STAGES:
        for key in ("matmul", "solve", "scalar"):
            data[name + "_" + key] = stages.get(name, {}).get(key, 0)
    data["aux_query"] = sum(data[name + "_matmul"] for name in ("query", "project", "output"))
    data["aux_support"] = total["matmul"] - data["aux_query"]
    data["covered"] = data["neural"] + total["matmul"]
    data["ivf_unpacked_high"] = data["covered"] - total["pad_flops"]
    data["ivf_unpacked_low"] = data["ivf_unpacked_high"] - total["tail_bound"]
    data["plus_solve"] = data["covered"] + total["solve"]
    data["plus_aux_scalar"] = data["plus_solve"] + total["scalar"]
    data["aux_fraction"] = total["matmul"] / data["neural"]
    data["examined_slots"] = total["centroid_scores"] + total["packed_slots"]
    if data["neural"] != data["tf_col"] + data["tf_row"] + data["tf_icl"] + net["decoder"]:
        raise ValueError("Incomplete neural map")
    return data
