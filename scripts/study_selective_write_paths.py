"""Separate the first block's four uses of the retrieved information.

    RUNNER=study_selective_write_paths GPUS=3 bash scripts/study_selective.sh a252_paths \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_write_paths.py --name a252_paths --summary st252_paths

Sixteen complete interventions, two packed-projection and four depth controls.
Credit the same fixed-order K for every path, using two output decodings.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
from _selective_write_paths import RULES, _predict, _summary
from study_selective_loo import _choose, _view
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


MODES = tuple(rule + suffix for rule in RULES for suffix in ("shift", "dual"))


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

    labels = y[ids][None]
    student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    extra = student._extra(target)
    h = tiled_rows(clf.model_, target[None], labels, config, args.encoder, extra_groups=extra)
    message = student._message(target, k)
    delta = message(h)
    with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
        active = model.prepare_repr_cache(h[:, :k].clone(), labels)
    for name in RULES:
        def forward() -> Tensor:
            with torch.autocast(x.device.type, enabled=config.ICL_CONFIG.use_amp):
                return _predict(model, active, h[:, k:], c, delta, name)[0].float() / clf.softmax_temperature

        output, cost = ledger.measure(forward)
        yield name + "shift", output + student.shift_, cost
        yield name + "dual", student._correct(query, output, message.scores[k:]), cost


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
        root = anchor.RESULTS / args.summary
        effects = _summary(pd.read_csv(root / "tables.csv"))
        effects.to_csv(root / "effects.csv", index=False, mode="x")
        return
    extra = ("_selective_write_paths.py", "study_selective_loo.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(n) for n in extra))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
