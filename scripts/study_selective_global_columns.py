"""How much full-column encoding is useful given the same sparse posterior?

    RUNNER=study_selective_global_columns GPUS=0,1,2,3 bash scripts/study_selective.sh a211_columns \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_global_columns.py --name a211_columns --summary st211_columns

Repeat with --reader loo for R-calibrated memory. All variants share the
same active IDs, omitted-bank groups, readout, class shifts and raw labels.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
from _selective_global_columns import carry_rows
from study_selective_loo import POINTS, _choose, _permutation, _view
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._anchor_posterior import RowMessage
from tabicl.selective import AnchorClassifier


RULES = ("local", "first", "second", "all", "omitted", "other", "wrong", "fullwrong")
MODES = tuple(rule + suffix for rule in RULES for suffix in ("raw", "shift", "dual", "nowrite"))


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

    def fit(labels: Tensor) -> AnchorClassifier:
        estimator = AnchorClassifier(
            model_path=anchor.OFFICIAL, active_rows=k, probe_rows=args.limit, feature_groups="repeats",
            min_class_rows=2048, readout="direct", row_memory="wide",
            cross_read=args.reader, prior_shift=True if args.reader == "fold" else "both",
            preprocessing="codes", encoder="first", sample_seed=seed, device="cuda:0", use_amp=True, blend=.25,
        )
        plan = AnchorPlan(ids, probes, None, "fixed", None)
        return estimator._fit_view(clf, args.encoder, x[:n], labels, plan)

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

    student = fit(y)
    extra = student._extra(target)
    scores = student._message(target, k).scores
    other = _permutation(y, ids, seed)
    depth = len(clf.model_.col_embedder.tf_col.blocks)
    for name, stop, truth, omit in (
        ("local", 0, y, False), ("first", 1, y, False), ("second", 2, y, False),
        ("all", depth, y, False), ("omitted", 1, y, True), ("other", depth, y, True),
        ("wrong", 1, other, False), ("fullwrong", depth, other, False),
    ):
        h = carry_rows(clf.model_, x, truth, ids, config, stop, extra, omit)
        output, cost = predict(h)
        yield name + "nowrite", student._correct(query, output, scores[k:]), cost
        output, cost = predict(h, RowMessage(scores, k, .5)(h))
        yield name + "raw", output, cost
        yield name + "shift", output + student.shift_, cost
        yield name + "dual", student._correct(query, output, scores[k:]), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose, _view)


def main() -> None:
    """Run paired controls or verify the number of real rows seen by each layer."""
    parser = anchor.parser(POINTS)
    parser.set_defaults(selectors=["sample"], encoder="first")
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--reader", choices=("fold", "loo"), default="fold")
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    extra = ("_selective_global_columns.py", "study_selective_loo.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(n) for n in extra))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
