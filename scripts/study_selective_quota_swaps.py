"""Retain the same class counts but optimize the choice of individual active rows.

    RUNNER=study_selective_quota_swaps GPUS=3,4,5,6,7 bash scripts/study_selective.sh a150_exchange \
        --profiles 1/4 1/8 1/2 --sample_seeds 17 71 209 --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a150_exchange --summary st150_exchange

The visible partition is fitted once per profile and trial. A selected ID
can be changed only to another visible example from the same class. The
probe fold and query set are the same across every alternative.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
from _selective_quota_swaps import addresses, exchange, systematic
import study_selective_path as path
from tabicl._model._anchor_calibration import RetrievalCalibration
from tabicl._model._anchor_distinct import LEAF_BUDGETS, LeafMemory
from tabicl._model._anchor_equality import EqualRows
from tabicl._model._anchor_graph import fit_graph
from tabicl._model._anchor_leaf import replay
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Fixed P, quotas, teacher and supervised coordinates
RULES = ("floor", "same", "loss", "path", "swap", "safe", "combined")
MODES = ("raw", "local", "both")


def _methods(
    tree, args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k, p = len(y), clf.n_classes_, len(ids), len(probes)
    bank, query, truth = x[:n], x[n:], y[probes]
    index = RetrievalCalibration.fit(bank, y, c, ids, probes, seed, args.adapt, True, args.representation)
    source = RankGroups.fit(bank, y, c, ids, probes, seed)
    target = torch.cat((bank[ids], bank[probes], query))
    visible = path.Evidence.fit(index, fair._order(index, seed), probes, query, seed, "none", args.penalty)
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")
    hidden = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra)
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    with torch.autocast(x.device.type, enabled=amp):
        active = model.prepare_repr_cache(hidden[:, :k].clone(), y[ids][None])

    def run() -> Tensor:
        with torch.autocast(x.device.type, enabled=amp):
            return read_context(model, active, hidden[:, k:], c)[0] / clf.softmax_temperature

    scores, cost = ledger.measure(run)
    local = visible.basis(scores)
    _, _, _, _, rate = LEAF_BUDGETS[args.budget]
    visible.leaf = LeafMemory(tree, replay(tree, bank[ids], y[ids], 3., rate, stable=True))
    yield "raw", scores[p:], cost
    yield "local", fair._read(local, truth, path.LOCAL, args.penalty), cost
    yield "both", visible.apply(scores), cost


# ---- Share fitted statistics only between methods on the current table
def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    tree = None
    choices: dict[str, tuple[Tensor, Tensor]] = {}
    current = None
    stages, depth, bins, sample, rate = LEAF_BUDGETS[args.budget]

    def plan(
        x: Tensor, y: Tensor, c: int, k: int, seed: int, limit: int, selection: str,
    ) -> tuple[Tensor, Tensor]:
        nonlocal tree, current, choices
        if current != (seed, k):
            base = AnchorPlan.build(x, y, c, k, seed, limit, "guided", 2048)
            v = _complement(base.probes[None], len(y))[0]
            initial = torch.searchsorted(v, base.ids)
            if not torch.equal(v[initial], base.ids):
                raise ValueError("Invalid visible prefix")
            original = y[v].long()
            tree = fit_graph(x[v], original, c, seed, stages, depth, bins, 16, sample, 3., rate, stable=True)
            addresses_v = addresses(tree, x[v], min(args.trees, stages[-1]))
            options = {"floor": initial}
            if "same" in args.selectors or "combined" in args.selectors:
                book = EqualRows.build(x[v], original, c, seed)
                options["same"] = systematic(original, initial, book.codes[book.order.argsort()], seed, c)
            if "loss" in args.selectors:
                prob = tree.retrieve(x[v])[..., -1].log_softmax(1)
                surprise = -prob.gather(1, original[:, None])[:, 0]
                options["loss"] = systematic(original, initial, surprise, seed, c)
            if "path" in args.selectors:
                key = addresses_v[:, 0]
                for col in range(1, min(60 // depth, addresses_v.size(1))):
                    key = (key << depth) | addresses_v[:, col]
                options["path"] = systematic(original, initial, key, seed, c)
            if any(s in args.selectors for s in ("swap", "safe", "combined")):
                chosen, hist = exchange(original, initial, addresses_v, 1 << depth, c, seed, args.rounds)
                options["swap"] = chosen
                options["safe"] = initial if base.effective == "impact" else chosen
                if "combined" in args.selectors:
                    options["combined"] = options["same"] if book.repeated > .30 else options["safe"]
                print("relative error", float(hist[-1] / hist[0].clamp_min(1e-9)), base.effective, flush=True)
            choices = {key: (v[idx], base.probes) for key, idx in options.items()}
            current = seed, k
        return choices[selection]

    def methods(*values: tuple) -> Iterator[tuple]:
        return _methods(tree, *values)

    return fair._outputs(args, batch, trials, methods, plan)


def main() -> None:
    """Audit the exact active-set and probe sizes for every selection rule."""
    parser = anchor.parser(RULES)
    parser.set_defaults(selectors=list(RULES))
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--penalty", type=float, default=24.)
    parser.add_argument("--adapt", type=int, default=16)
    parser.add_argument("--representation", choices=["hybrid", "normal"], default="hybrid")
    parser.add_argument("--budget", choices=list(LEAF_BUDGETS), default="deep")
    parser.add_argument("--trees", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=12)
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    files = Path(__file__), Path(fair.__file__), Path(path.__file__), Path(__file__).with_name("_selective_quota_swaps.py")
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
