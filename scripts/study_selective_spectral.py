"""Transfer low-rank global class tendencies through the existing K-row write.

    RUNNER=study_selective_spectral GPUS=4,5,6,7 bash scripts/study_selective.sh a241_spectral \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_spectral.py --name a241_spectral --summary st241_spectral

The new linear and Fourier summaries use labels from U alone. Compare a
correction to the output alone, the representation alone, both or neither.
All arms share the original K, input groups, frozen neural weights and all Q.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
from _selective_spectral import RULES, _scores
from study_selective_write_sources import _capture
from study_selective_loo import _choose, _view
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._anchor_posterior import RowMessage
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


MODES = ("paired", "late") + tuple(
    rule + suffix for rule in RULES for suffix in ("end", "write", "both", "late")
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

    student = AnchorClassifier.from_budget(anchor.OFFICIAL, k, sample_seed=seed, device="cuda:0")
    with _capture() as banks:
        student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    h = tiled_rows(
        clf.model_, target[None], y[ids][None], config, args.encoder, extra_groups=student._extra(target),
    )
    msg = student._message(target, k)
    prior = msg.scores[k:]
    alternatives = _scores(banks.pop(), msg.fold_order, query)
    base, cost = predict(h, msg(h))
    yield "paired", student._correct(query, base, prior), cost
    baseline, cost0 = predict(h)
    yield "late", student._correct(query, baseline, prior), cost0
    for tag, scores in alternatives.items():
        yield tag + "end", student._correct(query, base, scores[k:]), cost
        yield tag + "late", student._correct(query, baseline, scores[k:]), cost0
        output, output_cost = predict(h, RowMessage(scores, k, msg.gain, fold_order=msg.fold_order)(h))
        yield tag + "write", student._correct(query, output, prior), output_cost
        yield tag + "both", student._correct(query, output, scores[k:]), output_cost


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
    extra = ("_selective_spectral.py", "study_selective_loo.py", "study_selective_write_sources.py")
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(n) for n in extra))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
