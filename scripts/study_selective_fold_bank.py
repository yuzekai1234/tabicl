"""Use one support dictionary and subtract masked label counts instead of rebuilding it.

    RUNNER=study_selective_fold_bank GPUS=4,5,6,7 bash scripts/study_selective.sh a205_fold_bank \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_fold_bank.py --name a205_fold_bank --summary st205_fold_bank

The neural columns and selected row IDs never change. Compare raw logits,
the same output at fixed mixing weights, and a full-N neural control to
which exactly the same shallow score is given.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
from _selective_crossfit import Geometry, variants as multiple
from _selective_fold_bank import RULES, variants
from study_selective_label_source import _verify
from study_selective_loo import POINTS, _choose, _view
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_posterior import RowMessage
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


MODES = tuple(
    tag for key in RULES for tag in (key + "raw", key + "shift", key + "fixed", key + "dual", "shallow" + key, "full" + key)
)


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
            min_class_rows=2048, readout="direct", row_memory="wide", cross_read="loo", prior_shift="both",
            preprocessing="codes", encoder="first", sample_seed=seed, device="cuda:0", use_amp=True, blend=.25,
        )
        plan = AnchorPlan(ids, probes, None, "fixed", None)
        return estimator._fit_view(clf, args.encoder, x[:n], labels, plan)

    def encode(extra: Tensor | None) -> Tensor:
        return tiled_rows(clf.model_, target[None], y[ids][None], config, args.encoder, extra_groups=extra)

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
    h = encode(student._extra(target))
    default = student._message(target, k).scores
    reference = default[k:] + student.shallow_shift_
    group = student.groups_
    geo = Geometry.fit(group.x, group.y, c, seed, args.inner)

    def controls() -> Iterator[tuple[str, Tensor, Tensor]]:
        yield "original", default, reference
        paired = next(v for name, v in multiple(geo, target, y[ids]) if name == "pairedall")
        yield "pairedall", paired, paired[k:]
        for name, signal in variants(geo, target, y[ids]):
            yield name, signal, signal[k:]

    for name, scores, shallow in controls():
        logits, cost = predict(h, RowMessage(scores, k, .5)(h))
        shifted = logits + student.shift_
        yield name + "raw", logits, cost
        yield name + "shift", shifted, cost
        yield name + "fixed", .75 * shifted + .25 * reference, cost
        yield name + "dual", .75 * shifted + .25 * shallow, cost
        yield "shallow" + name, shallow, fair._cost(depth=len(dense_cost["calls"]))
        yield "full" + name, .75 * teacher + .25 * shallow, dense_cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose, _view)


def main() -> None:
    """Run paired controls or verify the number of real rows seen by each layer."""
    parser = anchor.parser(POINTS)
    parser.set_defaults(selectors=["sample"], encoder="first")
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--inner", choices=("none", "low", "wide"), default="wide")
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary, _verify)
        return
    extra = ("_selective_fold_bank.py", "_selective_crossfit.py", "_selective_anchor_refit.py", "study_selective_loo.py",
             "study_selective_label_source.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(n) for n in extra))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
