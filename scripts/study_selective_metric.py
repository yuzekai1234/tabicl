"""Compare full-bank metrics at fixed K, single backbone call and calibration set.

    RUNNER=study_selective_metric GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a121_metric \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor2048 --balance_jobs
    python scripts/study_selective_anchor.py --name a121_metric --summary st121_metric

The dual controls pay for two searches. Only the linear 16-step control
matches the original full-memory metric. No new deep states are generated.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from study_selective_allocation import RULES, _choose
from study_selective_duplicates import _variants
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration, _center, neighborhood_terms
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_metric import MAPS, MetricReader
from tabicl._model._anchor_order import ConditionalOrder, reserve
from tabicl._model._anchor_prior import PriorMass
from tabicl._model._tiled_context import tiled_logits


# ---- One deep reference shared by all search controls
SINGLE = {m: (m, 16) for m in MAPS}
SINGLE.update({f"iter{i}": ("linear", i) for i in (0, 4, 32, 64, 128)})
SINGLE.update({m + "64": (m, 64) for m in ("ranks", "indicator", "mixed")})
DUAL = ("ranks", "indicator", "iter64", "mixed64")
TERMS = ("pool", "delta", "pair")
OUTPUTS = {"conditional": TERMS, "adjust": (*TERMS, "prior"), "novel": (*TERMS, "new")}


def features(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, args: argparse.Namespace, seed: int,
) -> tuple:
    """Compute the same input channels and logits as the floor and prior controls."""
    n, c, k = len(view.y), view.clf.n_classes_, len(ids)
    x, y = view.x[:n], view.y
    probes = reserve(n, k, seed, args.limit, x.device)
    query = view.x[n:]
    source = RankGroups.fit(x, y, c, ids, probes, seed)
    index = RetrievalCalibration.fit(x, y, c, ids, probes, seed, 0, True)
    v = index.visible
    if index.column is None:
        raise ValueError("This study requires 128 visible rows")
    order = ConditionalOrder.fit(x[v], y[v], c, seed, index.column)
    pair_cal = order.terms(x[v], y[v], x[probes], c)
    pair_query = order.terms(x, y, query, c)
    target = torch.cat((x[ids], x[probes], query))
    clf = view.clf
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    (_, extra, _), = _variants(source, target, k, width, args, seed)

    def run() -> Tensor:
        out = tiled_logits(
            clf.model_, target[None], y[ids][None], clf.inference_config_, c, view.precision, extra_groups=extra,
        )
        return out[0].float() / clf.softmax_temperature

    scores, costs = ledger.measure(run)
    mass = PriorMass.fit(y, ids, probes, c)
    params = dict(probes=len(probes), source=len(source.y), first=source.order.first, second=source.order.second,
                  detail=source.order.detail, groups_added=extra.size(2))
    prefix = {"deep": _center(scores), "prior": mass.prior.expand_as(scores),
              "prior_shift": mass.shift.expand_as(scores)}
    return x, y, c, v, probes, query, scores, costs, params, prefix, pair_cal, pair_query


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    x, y, c, v, probes, query, scores, costs, params, prefix, pair_cal, pair_query = features(
        view, ids, ledger, args, seed,
    )
    p = len(probes)
    base = {}
    for mode, (mapping, steps) in SINGLE.items():
        reader = MetricReader.fit(x, y, c, v, seed, mapping, steps)
        near = torch.cat((reader.lookup(x[probes], True), reader.lookup(query, False)))
        terms = neighborhood_terms(scores, y, ids, near)
        if mode == "linear":
            base = {k + "_linear": val for k, val in terms.items()}
        for dual in range(1 + int(mode in DUAL)):
            combined = prefix | terms
            if dual:
                combined.update(base)
            fit = {k: v[:p] for k, v in combined.items()} | pair_cal
            test = {k: v[p:] for k, v in combined.items()} | pair_query
            opts = params | dict(searches=1 + dual, channels=len(reader.metric.precision), steps=steps + dual * 16)
            for tag, keys in OUTPUTS.items():
                head = Calibration.fit(fit, y[probes], keys, args.penalty)
                name = ("dual" if dual else "") + mode + "_" + tag
                yield name, head.apply(test)[None], costs, opts


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, _choose)


def main() -> None:
    """Compare support-fitted full-bank representations under matched backbone compute."""
    p = anchor.parser(RULES)
    p.set_defaults(selectors=["floor2048"], modes=["gated"], base="guided")
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "duplicates", "floor", "allocation", "metric"))
    methods = tuple(f"{m}_{t}" for m in (*SINGLE, *("dual" + k for k in DUAL)) for t in OUTPUTS)
    anchor.evaluate(args, methods, _outputs, files)


if __name__ == "__main__":
    main()
