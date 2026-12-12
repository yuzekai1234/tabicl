"""Causal controls at one fixed production selection, precision and preprocessing.

    RUNNER=study_selective_loo GPUS=0,1,2,3 bash scripts/study_selective.sh a186_sample \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_loo.py --name a186_sample --summary st186_sample

Use exactly the same fitted estimator and shallow prediction when ablating
the support and query sides of the residual. Also condition on all K IDs
when shuffling omitted labels, preserving every count and the true K labels.
The full+blend control uses the original N-row logits and the same prior.
All controls are standalone inference paths for layer accounting only.
Use --reader fold for the cross-fitted K readout instead of holding out R.
Use --reader paired to isolate each K fold's write projection as well.
Use --memory local to exclude the shallow trees for the whole study.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
from study_selective_label_source import _verify
from tabicl._model._anchor_memory import _complement
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


# ---- Production view, prior and support selection
POINTS = ("sample", "guided", "impact")
MODES = (
    "subset", "count", "only", "barewrite", "baredual", "columns", "columnsfix", "late",
    "support", "query", "both", "suppdual", "querydual", "shift", "dual", "shallow", "fullblend",
    "wrong", "wrongdual", "mismatch", "mismatchdual",
)


def _view(batch: tuple, seed: int, amp: bool) -> tuple:
    _, _, xtr, ytr, xte = batch
    estimator = AnchorClassifier(
        model_path=anchor.OFFICIAL, active_rows=len(ytr), preprocessing="codes", encoder="first",
        device="cuda:0", random_state=seed, use_amp=amp,
    ).fit(xtr, ytr)
    engine = estimator.engine_
    order = np.asarray(next(iter(engine.ensemble_generator_.class_shuffles_.values()))[0])
    x = torch.cat((estimator.support_, estimator._query(xte)))
    return engine, x, estimator.labels_, order


def _choose(
    x: Tensor, y: Tensor, c: int, k: int, seed: int, limit: int, selection: str,
) -> tuple[Tensor, Tensor]:
    plan = AnchorPlan.build(x, y, c, k, seed, limit, selection, 2048)
    return plan.ids, plan.probes[:0]


def _permutation(y: Tensor, ids: Tensor, seed: int) -> Tensor:
    """Destroy the omitted feature-label association, keeping K and N priors."""
    gen = torch.Generator(device=y.device).manual_seed(seed + 953)
    available = _complement(ids[None], len(y))[0]
    copy = y.clone()
    copy[available] = y[available[torch.randperm(len(available), generator=gen, device=y.device)]]
    return copy


def _placement(delta: Tensor, k: int, mode: str, seed: int) -> Tensor:
    """Ablate one receiver or destroy the K alignment without consulting Q."""
    if not 0 < k < delta.size(1) or delta.ndim != 3 or delta.size(0) != 1:
        raise ValueError("Expected one matched support and query sequence")
    copy = delta.clone()
    if mode == "support":
        copy[:, k:] = 0
    elif mode == "query":
        copy[:, :k] = 0
    elif mode == "mismatch":
        gen = torch.Generator(device=delta.device).manual_seed(seed + 955)
        copy[:, :k] = delta[:, torch.randperm(k, generator=gen, device=delta.device)]
    elif mode != "both":
        raise ValueError("Unknown receiver")
    return copy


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
        reader = getattr(args, "reader", "loo")
        estimator = AnchorClassifier(
            model_path=anchor.OFFICIAL, active_rows=k, probe_rows=args.limit, feature_groups="repeats",
            min_class_rows=2048, readout="direct", row_memory=getattr(args, "memory", "wide"),
            cross_read=reader, prior_shift="both" if reader == "loo" else True,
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
    message = student._message(target, k)
    prior = message.scores[k:]
    adjusted = prior if student.shallow_shift_ is None else prior + student.shallow_shift_
    yield "fullblend", .75 * teacher + .25 * adjusted, dense_cost
    yield "shallow", adjusted, fair._cost(depth=len(dense_cost["calls"]))
    bare = encode(None)
    baseline, cost = predict(bare)
    yield "subset", baseline, cost
    yield "count", baseline + student.shift_, cost
    yield "only", student._correct(query, baseline, prior), cost
    result, cost = predict(bare, message(bare))
    yield "barewrite", result, cost
    yield "baredual", student._correct(query, result, prior), cost
    del bare

    h = encode(student._extra(target))
    columns, cost = predict(h)
    yield "columns", columns, cost
    yield "columnsfix", columns + student.shift_, cost
    yield "late", student._correct(query, columns, prior), cost
    delta = message(h)
    for mode, mix in (("support", "suppdual"), ("query", "querydual"), ("both", "dual"), ("mismatch", "mismatchdual")):
        result, cost = predict(h, _placement(delta, k, mode, seed))
        yield mode, result, cost
        if mode == "both":
            yield "shift", result + student.shift_, cost
        yield mix, student._correct(query, result, prior), cost
    del h, delta, student, message

    altered = fit(_permutation(y, ids, seed))
    (wrong, other), cost = ledger.measure(lambda: altered._forward(query))
    yield "wrong", wrong, cost
    yield "wrongdual", altered._correct(query, wrong, other), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, _choose, _view)


def main() -> None:
    """Run paired controls or verify the number of real rows seen by each layer."""
    parser = anchor.parser(POINTS)
    parser.set_defaults(selectors=["sample"], encoder="first")
    parser.add_argument("--limit", type=int, default=4096)
    parser.add_argument("--reader", choices=("loo", "fold", "paired"), default="loo")
    parser.add_argument("--memory", choices=("wide", "local"), default="wide")
    args = parser.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary, _verify)
        return
    files = (Path(__file__), Path(fair.__file__), Path(__file__).with_name("study_selective_label_source.py"))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
