"""Attribute gains to the full shallow bank and K deep rows, also enhancing the teacher.

    RUNNER=study_selective_fair GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a96_fair \
        --profiles 1/4 1/2 1/8 --selectors impact --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_fair.py --name a96_fair --summary st96_fair

All predictions use a single preprocessing view. The fully augmented teacher
uses a separate N-P context to calibrate on P and the official N context to
predict Q. Its cost includes both. The shallow control has no neural states.
The diagnostic shares intermediate calculations, so it does not time them.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator
import dataclasses
import itertools
import json
import math
from pathlib import Path
import re

import pandas as pd
import torch
from torch import Tensor

import eval_clf as bench
import study_selective_anchor as anchor
import study_selective_evidence as setup
from study_selective import RESULTS, _summarize
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration, _center, neighborhood_terms
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_order import ConditionalOrder, reserved_selection
from tabicl._model._axis_regions import column_scale_gain
from tabicl._model._metric import MetricMemory
from tabicl._model._routed_search import nearest_keys, score_cells


# ---- Controls for a global retrieval index versus the same index restricted to K
MODES = (
    "subset", "temp", "active", "shuffle", "local", "pair", "both", "conditional",
    "shallow", "fulltemp", "fullboth", "fullconditional",
)
POOL = ("pool", "pair")
MIX = ("pool", "delta", "pair")


def _order(index: RetrievalCalibration, seed: int) -> ConditionalOrder:
    rows = index.visible
    first = index.column if index.column is not None else 0
    return ConditionalOrder.fit(index.x[rows], index.y[rows], index.memory.classes, seed, first)


def _terms(
    index: RetrievalCalibration, order: ConditionalOrder, probes: Tensor, query: Tensor, cal: Tensor, test: Tensor,
) -> tuple[dict, dict]:
    index = dataclasses.replace(index, column=None)
    x, y, v, c = index.x, index.y, index.visible, index.memory.classes
    fit = index.terms(x[probes], cal, True)
    out = index.terms(query, test)
    fit.update(order.terms(x[v], y[v], x[probes], c))
    out.update(order.terms(x, y, query, c))
    return fit, out


def _active(
    index: RetrievalCalibration, probes: Tensor, query: Tensor, cal: Tensor, test: Tensor, seed: int, steps: int,
) -> tuple[dict, dict]:
    """Restrict both the index fit and deployment lookup to the same K rows."""
    ids = index.ids
    x, y, c = index.x[ids], index.y[ids], index.memory.classes
    metric = MetricMemory.fit(x, y, c, seed, steps)
    first = int(column_scale_gain(x, y, c, seed)[1].argmax())
    order = ConditionalOrder.fit(x, y, c, seed, first)
    targets, scores = torch.cat((index.x[probes], query)), torch.cat((cal, test))
    z = ((targets - metric.mean) / metric.scale).clamp(-6, 6)
    near = nearest_keys(metric.bank, z, 64, score_cells(z), precision=metric.precision)
    values = {"deep": _center(scores)}
    values.update(neighborhood_terms(scores, y, torch.arange(len(y), device=y.device), near))
    values.update(order.terms(x, y, targets, c))
    return ({k: v[:len(cal)] for k, v in values.items()}, {k: v[len(cal):] for k, v in values.items()})


def _read(
    basis: tuple[dict, dict], truth: Tensor, prefixes: tuple[str, ...], penalty: float,
    substitute: tuple[Tensor, Tensor] | None = None,
) -> Tensor:
    """Substitute logits only for the pool/pair models, whose features do not use them."""
    fit, out = basis
    if substitute is not None:
        if "delta" in prefixes:
            raise ValueError("Delta requires its own matching logits")
        fit = fit | dict(deep=_center(substitute[0]))
        out = out | dict(deep=_center(substitute[1]))
    return Calibration.fit(fit, truth, prefixes, penalty).apply(out)


def _cost(*ledgers: dict, depth: int) -> dict:
    """Accumulate every actual block execution, including a second teacher call."""
    return {key: [sum(stats[key][layer] for stats in ledgers) for layer in range(depth)]
            for key in ("calls", "support", "summary", "query", "pairs", "query_pairs")}


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c = len(y), clf.n_classes_
    bank, query, truth = x[:n], x[n:], y[probes]
    depth = len(dense_cost["calls"])
    index = RetrievalCalibration.fit(bank, y, c, ids, probes, seed, args.adapt, True)
    order = _order(index, seed)
    target = torch.cat((x[ids], x[probes], query))
    scores, cost = ledger.measure(lambda: setup._predict(clf, target, y[ids], args.encoder))
    cal, test = scores[:len(probes)], scores[len(probes):]
    terms = _terms(index, order, probes, query, cal, test)
    for tag, features in (("subset", None), ("temp", ("empty",)), ("local", ("pool", "delta")),
                          ("pair", ("pair",)), ("both", POOL), ("conditional", MIX)):
        prediction = test if features is None else _read(terms, truth, features, args.penalty)
        yield tag, prediction, cost
    reduced = _active(index, probes, query, cal, test, seed, args.adapt)
    yield "active", _read(reduced, truth, POOL, args.penalty), cost
    # Preserve the lookup geometry, active labels and calibration truths exactly.
    omitted = _complement(torch.cat((ids, probes))[None], n)[0]
    generator = torch.Generator(device=x.device).manual_seed(seed + 7)
    permuted = y.clone()
    permuted[omitted] = y[omitted[torch.randperm(len(omitted), generator=generator, device=x.device)]]
    random = _terms(dataclasses.replace(index, y=permuted), order, probes, query, cal, test)
    yield "shuffle", _read(random, truth, MIX, args.penalty), cost
    # Constant prior and identical pool/ordered evidence, no deep logits or active mask.
    prior = (torch.bincount(y[index.visible].long(), minlength=c) + 1.).log()
    constant = (prior.expand_as(cal), prior.expand_as(test))
    yield "shallow", _read(terms, truth, POOL, args.penalty, constant), _cost(depth=depth)

    # Independently calibrate the full model. The added prediction of probe
    # rows never sees their labels or features as support rows.
    visible = index.visible
    calibration_x = torch.cat((x[visible], x[probes]))
    full_cal, extra_cost = ledger.measure(lambda: setup._predict(clf, calibration_x, y[visible], args.encoder))
    full_cost = _cost(dense_cost, extra_cost, depth=depth)
    for tag, prefix in (("fulltemp", ("empty",)), ("fullboth", POOL)):
        result = _read(terms, truth, prefix, args.penalty, (full_cal, teacher))
        yield tag, result, full_cost
    # Also give the full predictor the K-mask difference features as extra
    # explanatory variables, using its own correct prior in those features.
    full = _terms(index, order, probes, query, full_cal, teacher)
    yield "fullconditional", _read(full, truth, MIX, args.penalty), full_cost


# ---- Paired study and explicit multi-forward accounting
@torch.no_grad()
def _outputs(
    args: argparse.Namespace,
    batch: tuple,
    trials: list[int],
    methods: Callable = _methods,
    choose: Callable = reserved_selection,
    transform: Callable = setup._features,
) -> Iterator[tuple]:
    clf, x, y, order = transform(batch, args.seed, args.encoder != "fp32")
    name, split = batch[:2]
    base = setup._base(batch, clf.n_classes_)
    n = len(y)
    ledger = anchor.DeepLedger(clf.model_.icl_predictor)
    teacher, full = ledger.measure(lambda: setup._predict(clf, x, y, args.encoder))
    with anchor._path(args).open("a") as fp:
        if args.sample_seeds[0] in trials:
            meta = setup._meta(base)
            anchor._trace(fp, meta, full, anchor._signature(torch.arange(n)), dict(probes=0, role="dense"))
            yield meta, teacher.softmax(1).cpu().numpy()[:, order], clf.classes_
        for profile, trial in itertools.product(args.profiles, trials):
            seed = bench._seed(name, split, trial)
            k = math.ceil(n / int(profile.split("/")[1]))
            for selection in args.selectors:
                ids, probes = choose(x[:n], y, clf.n_classes_, k, seed, args.limit, selection)
                signature = anchor._signature(ids)
                info = setup._stats(base, trial, profile, ids[None], y, x.new_ones(len(x) - n, 1))
                for tag, prediction, costs in methods(args, clf, x, y, seed, ids, probes, ledger, teacher, full):
                    meta = info | dict(strategy=selection + "_" + tag, policy="single")
                    role = "shallow" if tag.startswith("shallow") else "full" if tag.startswith("full") else "anchor"
                    # The profile identifies the K-mask used in the paired comparison.
                    # k counts the actual total support slots of this specific control.
                    slots = costs["support"][0]
                    meta.update(k=slots, fraction=slots / n, coverage=min(slots / n, 1.))
                    detail = dict(probes=len(probes), role=role, selection=k, fold=anchor._signature(probes))
                    anchor._trace(fp, meta, costs, signature, detail)
                    yield meta, prediction.softmax(1).cpu().numpy()[:, order], clf.classes_
            print(name, profile, trial, flush=True)


def _verify(record: dict) -> dict:
    n, q, p = int(record["n"]), int(record["q"]), int(record["probes"])
    role = record["role"]
    if role == "dense":
        plan = [(n, q)]
    else:
        k = math.ceil(n / int(record["profile"].split("/")[1]))
        if k != record["selection"] or not 0 < p <= n - k:
            raise ValueError("Invalid support or calibration budget")
        plan = {"anchor": [(k, p + q)], "shallow": [], "full": [(n, q), (n - p, p)]}[role]
    expected = dict(calls=len(plan), support=sum(k for k, _ in plan), summary=0,
                    query=sum(t for _, t in plan), pairs=sum(k * k for k, _ in plan),
                    query_pairs=sum(k * t for k, t in plan))
    layers = len(record["calls"])
    if not layers or record["k"] != expected["support"] or any(
        record[key] != [value] * layers for key, value in expected.items()
    ):
        raise ValueError("Unaccounted ICL operations in control")
    return dict(layers=layers, updates=sum(record["support"]), summaries=0, calls=sum(record["calls"]),
                query_updates=sum(record["query"]), calibration_updates=0 if role == "shallow" else p * layers,
                fraction=record["k"] / n, state_ratio=(expected["support"] + expected["query"]) / (n + q),
                total_pairs=(expected["pairs"] + expected["query_pairs"]) / ((n + q) * n),
                pair_ratio=expected["pairs"] / (n * n), query_ratio=expected["query_pairs"] / (n * q))


def summarize(name: str, out: str) -> None:
    """Validate probes, selections and every layer before showing any numbers."""
    if not all(re.fullmatch("[a-zA-Z0-9_-]+", v) for v in (name, out)):
        raise ValueError("Invalid study name")
    root = RESULTS / name
    scores = pd.concat([pd.read_csv(p) for p in sorted(root.glob("study_*.csv"))], ignore_index=True)
    trace = pd.DataFrame([json.loads(line) for p in root.glob("trace_*.jsonl") for line in p.read_text().splitlines()])
    paired = scores.merge(trace, how="outer", on=anchor.IDENTITY, validate="one_to_one", indicator=True)
    if not (paired._merge == "both").all():
        raise ValueError("Missing costs or scores")
    measured = []
    for r in paired.to_dict("records"):
        fields = {k: r[k] for k in (*anchor.IDENTITY, "n", "q", "k", "indices", "fold", "role")}
        measured.append(fields | _verify(r))
    data = pd.DataFrame(measured)
    data["selector"] = data.strategy.str.split("_", n=1).str[0]
    groups = data[data.role != "dense"].groupby(["dataset", "split", "profile", "trial", "selector"])
    if (groups[["indices", "fold"]].nunique() != 1).any().any():
        raise ValueError("Mismatched folds or anchors")
    _summarize(name, out)
    data.to_csv(RESULTS / out / "costs.csv", index=False, mode="x")
    print("Checked", len(data), "layer traces", sorted(data.layers.unique()))


def main() -> None:
    """Run or verify the matched control grid."""
    p = anchor.parser()
    p.set_defaults(selectors=["impact"])
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    args = p.parse_args()
    if args.summary:
        summarize(args.name, args.summary)
        return
    anchor.evaluate(args, MODES, _outputs, (Path(__file__),))


if __name__ == "__main__":
    main()
