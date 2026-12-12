"""Match support and query calibration masks in one deep call.

    RUNNER=study_selective_fold_queries GPUS=4,5,6,7 bash scripts/study_selective.sh a248_halves \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_fold_queries.py --name a248_halves --summary st248_halves

Compare disjoint halves, four-way folds, disjoint maps with swapped query
scores and repeated rotations, all computed on the same full feature index.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
import json
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
from _selective_fold_queries import RULES, _capture, _writes
from study_selective_loo import _choose, _view
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


MODES = tuple(rule + suffix for rule in RULES for suffix in ("shift", "dual", "masked"))


# ---- Measure all calls and reuse only the shared experimental factors
def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k = len(y), clf.n_classes_, len(ids)
    query = x[n:]
    target = torch.cat((x[ids], query))
    model, config = clf.model_.icl_predictor, clf.inference_config_
    if len(probes) or args.encoder != "first":
        raise ValueError("Use the production AMP policy with zero probe slots")

    def predict(h: Tensor, delta: Tensor | None = None) -> tuple[Tensor, dict]:
        def forward() -> Tensor:
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                active = model.prepare_repr_cache(h[:, :k].clone(), y[ids][None])
                test = h[:, k:]
                if delta is not None:
                    active = (active.float() + delta[:, :k]).to(active.dtype)
                    test = (test.float() + delta[:, k:]).to(test.dtype)
                return read_context(model, active, test, c)[0].float() / clf.softmax_temperature

        return ledger.measure(forward)

    labels = y[ids][None]
    student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    with _capture() as capture:
        student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    extra = student._extra(target)
    h = tiled_rows(clf.model_, target[None], labels, config, args.encoder, extra_groups=extra)
    message = student._message(target, k)
    diag = dict(seed=seed, n=n, k=k, q=len(query), selection=anchor._signature(ids))
    for name, delta, masked in _writes(capture[0], h, query, message, seed, diag):
        output, cost = predict(h, delta)
        yield name + "shift", output + student.shift_, cost
        yield name + "dual", student._correct(query, output, message.scores[k:]), cost
        yield name + "masked", student._correct(query, output, masked), cost
    with (anchor.RESULTS / args.name / f"halves_{args.shard:02d}.jsonl").open("a") as fp:
        print(json.dumps(diag, allow_nan=False), file=fp)


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose, _view)


def main() -> None:
    """Run paired controls or verify the number of real rows seen by each layer."""
    parser = anchor.parser(("sample",))
    parser.set_defaults(selectors=["sample"], encoder="first")
    parser.add_argument("--limit", type=int, default=4096)
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    extra = ("_selective_fold_queries.py", "study_selective_loo.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(n) for n in extra))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
