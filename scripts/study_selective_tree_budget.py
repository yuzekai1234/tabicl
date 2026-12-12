"""Compare the accuracy of lighter and deeper retrieval banks at fixed row IDs.

    RUNNER=study_selective_tree_budget GPUS=3,4,5,6,7 bash scripts/study_selective.sh a147_budget \
        --profiles 1/4 1/8 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a147_budget --summary st147_budget

The V and K trajectories for one setting share only its learned partitions.
A shared metric, lookup, deep prediction and calibration fold are used in
every comparison. No query labels or timing enter these budget choices.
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
import study_selective_path as path
from tabicl._model._anchor_calibration import RetrievalCalibration, _center
from tabicl._model._anchor_distinct import LeafMemory
from tabicl._model._anchor_graph import fit_graph
from tabicl._model._anchor_leaf import replay
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Stages, depth, bins, sampled columns, sampled rows, step size, regularizer
RECIPES = {
    "low": ((2, 6, 16), 6, 32, 16, 8192, .35, 3.),
    "deep": ((4, 16, 48), 7, 64, 16, 16384, .25, 3.),
    "wide": ((4, 12, 32), 8, 128, 16, 16384, .30, 3.),
    "long": ((8, 32, 96), 7, 64, 16, 16384, .20, 3.),
    "compact": ((2, 6, 16), 8, 64, 16, 8192, .43, 2.),
    "coarse": ((2, 6, 16), 9, 32, 12, 8192, .43, 3.),
    "lean": ((3, 9, 24), 8, 64, 12, 8192, .35, 3.),
    "leaner": ((3, 9, 24), 7, 64, 8, 8192, .35, 3.),
    "steep": ((3, 9, 24), 9, 64, 16, 16384, .35, 3.),
    "tall": ((4, 12, 32), 9, 64, 12, 16384, .30, 3.),
    "taller": ((4, 12, 32), 10, 64, 16, 16384, .30, 3.),
    "stout": ((4, 12, 32), 8, 64, 16, 16384, .35, 3.),
    "fine": ((3, 9, 24), 8, 128, 16, 16384, .36, 2.),
    "finegrain": ((4, 16, 48), 9, 128, 16, 16384, .25, 3.),
}


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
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
    v = index.visible
    prior = _center((torch.bincount(y[v].long(), minlength=c) + 1.).log())
    simple = visible.basis(prior.expand(len(target) - k, -1))
    empty = fair._cost(depth=len(dense_cost["calls"]))
    yield "local", fair._read(local, truth, path.LOCAL, args.penalty), cost
    for name in args.recipes:
        stages, depth, bins, d, sample, rate, ridge = RECIPES[name]
        tree = fit_graph(bank[v], y[v], c, seed, stages, depth, bins, d, sample, ridge, rate, stable=True)
        leaves = LeafMemory(tree, replay(tree, bank[ids], y[ids], ridge, rate, stable=True))
        a, b = leaves.terms(bank[probes]), leaves.terms(query)
        terms = local[0] | a, local[1] | b
        linear = simple[0] | a, simple[1] | b
        yield "shallow" + name, fair._read(linear, truth, path.ALL, args.penalty), empty
        yield name, fair._read(terms, truth, path.ALL, args.penalty), cost
        yield name + "solo", fair._read(terms, truth, (*path.LOCAL, "tree"), args.penalty), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def main() -> None:
    """Validate lower cost and stronger shallow memories against a fixed deep model."""
    parser = path.parser()
    parser.add_argument("--recipes", nargs="+", choices=list(RECIPES), default=list(RECIPES))
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    modes = ["local"]
    for tag in args.recipes:
        modes.extend((tag, tag + "solo", "shallow" + tag))
    anchor.evaluate(args, tuple(modes), _outputs, (Path(__file__), Path(fair.__file__), Path(path.__file__)))


if __name__ == "__main__":
    main()
