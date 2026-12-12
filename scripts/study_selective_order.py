"""Reserve calibration rows before selecting anchors and test conditional orders.

    RUNNER=study_selective_order GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a93_order \
        --profiles 1/4 1/2 --selectors sample impact blend --limit 4096 --balance_jobs
    python scripts/study_selective_anchor.py --name a93_order --summary st93_order

Fits use only supports. A single unlabeled probe block is charged at every
layer. The corresponding labels are never used to select anchors or fit the
internal distance metric. They are used to fit a low-capacity readout.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

from torch import Tensor

import study_selective_anchor as anchor
from study_selective_calibration import predict
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration
from tabicl._model._anchor_order import ConditionalOrder, reserve
from tabicl._model._anchor_policy import RULES, AnchorPlan


# ---- Choose the probe fold before stratification
TERMS = {
    "temp": ("empty",),
    "knn": ("pool", "delta"),
    "mix": ("pool", "delta", "axis"),
    "order": ("pair",),
    "conditional": ("pool", "delta", "pair"),
    "combined": ("pool", "delta", "pair", "axis"),
}


def select(view: anchor.View, k: int, seed: int, selection: str, args: argparse.Namespace) -> Tensor:
    """First draw the probe fold, then pick exactly K among the remaining N-P rows."""
    n = len(view.y)
    plan = AnchorPlan.build(view.x[:n], view.y, view.clf.n_classes_, k, seed, args.limit, selection)
    return plan.ids


def _methods(
    view: anchor.View,
    ids: Tensor,
    ledger: anchor.DeepLedger,
    unused,
    args: argparse.Namespace,
    seed: int,
) -> Iterator[tuple]:
    n, c = len(view.y), view.clf.n_classes_
    probes = reserve(n, len(ids), seed, args.limit, ids.device)
    cal, test, costs = predict(view, ids, probes, ledger)
    index = RetrievalCalibration.fit(view.x[:n], view.y, c, ids, probes, seed, args.adapt, True)
    x, y = view.x[index.visible], view.y[index.visible]
    order = ConditionalOrder.fit(x, y, c, seed, index.column)
    extra = {"probes": len(probes), **vars(order)}
    yield "subset", test[None], costs, extra
    fit_terms = index.terms(view.x[probes], cal, calibration=True)
    query_terms = index.terms(view.x[n:], test)
    fit_terms.update(order.terms(x, y, view.x[probes], c))
    query_terms.update(order.terms(view.x[:n], view.y, view.x[n:], c))
    for tag, prefixes in TERMS.items():
        fit = Calibration.fit(fit_terms, view.y[probes], prefixes, args.penalty)
        detail = extra | dict(coeff=fit.weights.tolist(), basis=fit.names)
        yield tag, fit.apply(query_terms)[None], costs, detail


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, select)


def main() -> None:
    """Run a shard with a fixed calibration fold."""
    p = anchor.parser(RULES)
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    sources = (Path(__file__), Path(__file__).with_name("study_selective_calibration.py"))
    anchor.evaluate(args, ("subset", *TERMS), _outputs, sources)


if __name__ == "__main__":
    main()
