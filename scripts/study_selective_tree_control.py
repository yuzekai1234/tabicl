"""Replace the task-local leaf tables by an off-the-shelf supervised learner.

    RUNNER=study_selective_tree_control GPUS=0,1,2 bash scripts/study_selective.sh a154_control \
        --profiles 1/4 --sample_seeds 17 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a154_control --summary st154_control

All models see identical preprocessed columns. The N-only reference sees
all labels except Q. Every stacked model is fitted on the same held-out P,
using trees trained solely on V=N-P or K. None is used to set hyperparameters
per table. Training and prediction diagnostics are not end-to-end timings.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
from pathlib import Path

import torch
from torch import Tensor
import xgboost as xgb

from profile_selective import RESULTS, _clock
import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_evidence as setup
import study_selective_fair as fair
import study_selective_path as path
from tabicl._model._anchor_calibration import RetrievalCalibration, _center
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._tiled_context import tiled_logits


# ---- Fixed tree and stacking budgets
ROUNDS = (64, 128, 256)
MODES = tuple(f"shallow{key}{t}" for key in ("N", "V", "K") for t in ROUNDS) + (
    "shallowX", "shallowLocal", "shallowGap", "subsetX", "subsetLocal", "subsetGap",
    "inputX", "inputLocal", "inputGap", "fullX", "fullLocal", "fullGap",
)


def _boost(train: Tensor, labels: Tensor, test: Tensor, classes: int, seed: int) -> dict[int, Tensor]:
    """Use the same depth, learning rate, device and tree count on every task."""
    params = dict(tree_method="hist", device="cuda", max_depth=6, eta=.1, nthread=4, seed=seed)
    if classes == 2:
        params.update(objective="binary:logistic", base_score=.5)
    else:
        params.update(objective="multi:softprob", num_class=classes)
    x = xgb.DMatrix(train.cpu().float().numpy(), label=labels.cpu().numpy(), nthread=4)
    z = xgb.DMatrix(test.cpu().float().numpy(), nthread=4)
    model = xgb.train(params, x, num_boost_round=max(ROUNDS))
    scores = {}
    for t in ROUNDS:
        margin = model.predict(z, output_margin=True, iteration_range=(0, t))
        out = torch.as_tensor(margin, device=train.device)
        if classes == 2:
            out = torch.stack((torch.zeros_like(out), out), dim=-1)
        scores[t] = _center(out)
    return scores


# ---- Paired neural and shallow baselines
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
    v = index.visible
    depth = len(dense_cost["calls"])
    empty = fair._cost(depth=depth)
    log = RESULTS / args.name / f"boost_{args.shard:02d}.jsonl"
    trees = {}
    for tag, rows in (("N", torch.arange(n, device=x.device)), ("V", v), ("K", ids)):
        tic = _clock()
        trees[tag] = _boost(bank[rows], y[rows], query if tag == "N" else target[k:], c, seed)
        delta = (_clock() - tic) * 1000
        diag = dict(seed=seed, n=n, k=k, p=p, q=len(query), arm=tag, ms=delta, version=xgb.__version__)
        with log.open("a") as fp:
            print(json.dumps(diag), file=fp)
        for t in ROUNDS:
            yield f"shallow{tag}{t}", trees[tag][t][-len(query):], empty

    features = {f"tree{t}": trees["V"][t] for t in ROUNDS}
    features.update({f"gap{t}": trees["V"][t] - trees["K"][t] for t in ROUNDS})
    prior = _center((torch.bincount(y[v].long(), minlength=c) + 1.).log())
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")

    def run(groups: Tensor | None = None) -> Tensor:
        out = tiled_logits(
            clf.model_, target[None], y[ids][None], clf.inference_config_, c, args.encoder, extra_groups=groups,
        )
        return out[0].float() / clf.softmax_temperature

    raw, short = ledger.measure(run)
    enriched, cost = ledger.measure(lambda: run(extra))
    holdout = torch.cat((bank[v], bank[probes]))
    cal, other = ledger.measure(lambda: setup._predict(clf, holdout, y[v], args.encoder))
    full = fair._cost(dense_cost, other, depth=depth)
    for tag, scores, spent in (
        ("shallow", prior.expand(len(target) - k, -1), empty), ("subset", raw, short),
        ("input", enriched, cost), ("full", torch.cat((cal, teacher)), full),
    ):
        a, b = visible.basis(scores)
        a.update({key: value[:p] for key, value in features.items()})
        b.update({key: value[p:] for key, value in features.items()})
        for name, cols in (("X", ("tree",)), ("Local", (*path.LOCAL, "tree")), ("Gap", path.ALL)):
            yield tag + name, fair._read((a, b), truth, cols, args.penalty), spent


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def main() -> None:
    """Compare ordinary supervised trees with selective neural conditioning."""
    args = path.parser().parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    anchor.evaluate(args, MODES, _outputs, (Path(__file__), Path(fair.__file__), Path(path.__file__)))


if __name__ == "__main__":
    main()
