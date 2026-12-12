"""Calibrate a single K-deep context against disjoint, support-only probe rows.

    RUNNER=study_selective_calibration GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a90_calibrate \
        --profiles 1/4 1/2 1/8 --selectors sample --balance_jobs
    python scripts/study_selective_anchor.py --name a90_calibrate --summary st90_calibrate

All controls include the probe forward. The support-side fold is internal to
the *training* split. Upstream stratification still uses all training labels.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration, heldout


# ---- Probe predictions are scored as queries and cannot act as deep keys
GROUPS = {
    "temp": ("empty",),
    "pool": ("pool",),
    "delta": ("delta",),
    "new": ("new",),
    "axis": ("axis",),
    "mix": ("pool", "delta", "axis"),
    "both": ("pool", "delta", "new", "axis"),
}
GEOMETRY = {"l2": 0, "nca": 16}


def predict(
    view: anchor.View, ids: Tensor, probes: Tensor, ledger: anchor.DeepLedger,
) -> tuple[Tensor, Tensor, dict]:
    """Issue one forward on the selected support rows, calibration rows and queries."""
    inp = torch.cat((view.x[ids], view.x[probes], view.x[len(view.y):]))
    raw, costs = ledger.measure(lambda: anchor.setup._predict(view.clf, inp, view.y[ids], view.precision))
    return raw[:len(probes)], raw[len(probes):], costs


def _methods(
    view: anchor.View,
    ids: Tensor,
    ledger: anchor.DeepLedger,
    unused,
    args: argparse.Namespace,
    seed: int,
) -> Iterator[tuple]:
    n = len(view.y)
    probes = heldout(ids, n, seed, args.limit)
    cal, test, costs = predict(view, ids, probes, ledger)
    extra = {"probes": len(probes)}
    yield "subset", test[None], costs, extra
    yield "fixed_pool", view.evidence(ids).correction(test, "pool", .15)[None], costs, extra
    for mode, steps in GEOMETRY.items():
        index = RetrievalCalibration.fit(view.x[:n], view.y, view.clf.n_classes_, ids, probes, seed, steps, True)
        fit_terms = index.terms(view.x[probes], cal, calibration=True)
        query_terms = index.terms(view.x[n:], test)
        for tag, prefixes in GROUPS.items():
            fit = Calibration.fit(fit_terms, view.y[probes], prefixes, args.penalty)
            detail = extra | dict(column=index.column, coeff=fit.weights.tolist(), basis=fit.names)
            yield mode + "_" + tag, fit.apply(query_terms)[None], costs, detail


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None)


def main() -> None:
    """Run the matched query correction study."""
    p = anchor.parser()
    p.add_argument("--limit", type=int, default=1536)
    p.add_argument("--penalty", type=float, default=24.)
    p.set_defaults(selectors=["sample"])
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    methods = ("subset", "fixed_pool", *(g + "_" + t for g in GEOMETRY for t in GROUPS))
    anchor.evaluate(args, methods, _outputs, (Path(__file__),))


if __name__ == "__main__":
    main()
