"""Disentangle SSMax source length from actual support length on longdev.

    RUNNER=study_selective_source_length GPUS=3 bash scripts/study_selective.sh a250_length \
        --profiles 1/4 1/2 1/8 --sample_seeds 17 71 209 --selectors sample --encoder first --balance_jobs
    python scripts/study_selective_source_length.py --name a250_length --summary st250_length

Modify only the length input of the ICL SSMax modules. Do not touch actual
support counts, the column encoder, labels, selection, posterior or output
mixture. The controls use the exact same shallow write, or turn it off.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
import math
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
import study_selective_fair as fair
from study_selective_loo import _choose, _view
from tabicl._model._anchor_policy import AnchorPlan
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows
from tabicl.selective import AnchorClassifier


RULES = ("actual", "shorter", "geometric", "original", "early", "middle", "late", "taper", "reverse")
MODES = tuple(rule + suffix for rule in RULES for suffix in ("plain", "late", "shift", "dual"))


# ---- Log-length interventions in the ICL stack only
def _lengths(n: int, k: int, layers: int, rule: str) -> tuple[int, ...]:
    if not 2 <= k < n or layers < 3 or rule not in RULES:
        raise ValueError("Invalid schedule")
    if rule in ("actual", "shorter", "geometric", "original"):
        value = {"actual": k, "shorter": max(2, k // 2), "geometric": round(math.sqrt(n * k)), "original": n}
        return (value[rule],) * layers
    if rule in ("early", "middle", "late"):
        part = ("early", "middle", "late").index(rule)
        return tuple(n if 3 * i // layers == part else k for i in range(layers))
    schedule = tuple(round(n * (k / n) ** (i / (layers - 1))) for i in range(layers))
    return schedule if rule == "taper" else schedule[::-1]


@contextmanager
def _scale(predictor, n: int, k: int, rule: str) -> Iterator[None]:
    """Require every SSMax to see K keys, even when given a counterfactual length."""
    blocks = predictor.tf_icl.blocks
    targets = _lengths(n, k, len(blocks), rule)
    calls = [0] * len(blocks)

    def hook(i: int):
        def change(module, inputs):
            q, size = inputs
            if size != k:
                raise ValueError(f"Unexpected source size {size} instead of {k}")
            calls[i] += 1
            return q, targets[i]

        return change

    with ExitStack() as context:
        for i, block in enumerate(blocks):
            scale = block.attn.ssmax_layer
            if scale is None:
                raise ValueError("Expected a length-dependent ICL attention")
            handle = scale.register_forward_pre_hook(hook(i))
            context.callback(handle.remove)
        yield
        if min(calls) < 1:
            raise ValueError("A block did not use a source length")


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
    student._fit_view(clf, args.encoder, x[:n], y, AnchorPlan(ids, probes, None, "fixed", None))
    extra = student._extra(target)
    h = tiled_rows(clf.model_, target[None], labels, config, args.encoder, extra_groups=extra)
    message = student._message(target, k)
    delta = message(h)
    for rule in RULES:
        with _scale(model, n, k, rule):
            output, cost = predict(h, None)
        yield rule + "plain", output + student.shift_, cost
        yield rule + "late", student._correct(query, output, message.scores[k:]), cost
        with _scale(model, n, k, rule):
            output, cost = predict(h, delta)
        yield rule + "shift", output + student.shift_, cost
        yield rule + "dual", student._correct(query, output, message.scores[k:]), cost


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
    extra = ("study_selective_loo.py",)
    files = (Path(__file__), Path(fair.__file__), *(Path(__file__).with_name(n) for n in extra))
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
