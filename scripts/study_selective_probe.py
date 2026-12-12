"""Read the errors of probe neighbors in raw and ICL query representations.

    RUNNER=study_selective_probe GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a108_error \
        --profiles 1/4 1/2 --selectors guided --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a108_error --summary st108_error

Probe rows are already charged as deep queries. All derivative features
are built from these rows and shallow lookups without extra deep calls.
No production label or other production row participates in the fit.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from study_selective_order import select
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._anchor_order import ConditionalOrder, reserve
from tabicl._model._anchor_policy import RULES
from tabicl._model._anchor_probe import ProbeMemory
from tabicl._model._tiled_context import tiled_logits


# ---- A shared probe set. Frozen choices of distance and depth
BASE = ("pool", "delta", "pair")
MODES = ("raw", "pred", "start", "early", "mid", "late", "mismatch")


def _basis() -> dict[str, tuple[str, ...]]:
    methods = {"conditional": BASE}
    for name in MODES:
        for signal in ("vote", "res"):
            methods[name + signal] = BASE + (name + signal,)
    methods["stacked"] = BASE + ("earlyres", "midres", "lateres", "rawres")
    methods["error"] = ("earlyres", "midres", "lateres", "rawres")
    methods["earlyboth"] = BASE + ("earlyres", "earlyvote")
    return methods


def _forward(
    view: anchor.View, ids: Tensor, probes: Tensor, target: Tensor, source: RankGroups, ledger: anchor.DeepLedger,
) -> tuple[Tensor, dict, dict]:
    """Take only the query suffix, after an exact check on every support update."""
    clf, k = view.clf, len(ids)
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    extra = source.retrieve(target, k, width, "axis")
    features = {}

    def run() -> Tensor:
        pred = tiled_logits(
            clf.model_, target[None], view.y[ids][None], clf.inference_config_, clf.n_classes_,
            view.precision, extra_groups=extra,
        )
        return pred[0].float() / clf.softmax_temperature

    def save(name: str, x: Tensor) -> None:
        features[name] = x[0, k:].clone()

    blocks = clf.model_.icl_predictor.tf_icl.blocks
    if len(blocks) != 12 or not len(probes):
        raise ValueError("Expected a twelve-block v2 checkpoint with probe rows")
    handles = [blocks[0].register_forward_pre_hook(
        lambda block, args, kwargs: save("start", args[0] if args else kwargs["q"]), with_kwargs=True,
    )]
    for step, name in ((2, "early"), (6, "mid"), (12, "late")):
        handles.append(blocks[step - 1].register_forward_hook(
            lambda block, args, out, name=name: save(name, out),
        ))
    try:
        raw, costs = ledger.measure(run)
    finally:
        for h in handles:
            h.remove()
    return raw, costs, features


def _methods(
    view: anchor.View, ids: Tensor, ledger: anchor.DeepLedger, unused, args: argparse.Namespace, seed: int,
) -> Iterator[tuple]:
    n, c, k = len(view.y), view.clf.n_classes_, len(ids)
    x, y, query = view.x[:n], view.y, view.x[n:]
    probes = reserve(n, k, seed, args.limit, x.device)
    p = len(probes)
    source = RankGroups.fit(x, y, c, ids, probes, seed)
    index = RetrievalCalibration.fit(x, y, c, ids, probes, seed, args.adapt, True)
    v = index.visible
    order = ConditionalOrder.fit(x[v], y[v], c, seed, index.column)
    target = torch.cat((x[ids], x[probes], query))
    scores, costs, features = _forward(view, ids, probes, target, source, ledger)
    fit = index.terms(x[probes], scores[:p], calibration=True)
    fit.update(order.terms(x[v], y[v], x[probes], c))
    predict = index.terms(query, scores[p:])
    predict.update(order.terms(x, y, query, c))

    z = index.memory
    features["raw"] = ((target[k:] - z.mean) / z.scale).clamp(-6, 6) * z.precision.sqrt()
    features["pred"] = scores.softmax(-1).sqrt()
    features["mismatch"] = features["early"]
    for name in MODES:
        signal = features[name]
        mem = ProbeMemory.build(signal[:p], scores[:p], y[probes], unit=name not in ("raw", "pred"))
        fit.update(mem.terms(name, mismatch=name == "mismatch"))
        predict.update(mem.terms(name, signal[p:], mismatch=name == "mismatch"))
    for tag, terms in _basis().items():
        model = Calibration.fit(fit, y[probes], terms, args.penalty)
        params = dict(probes=p, source=len(source.y), prefix=terms, weights=model.weights.tolist())
        yield tag, model.apply(predict)[None], costs, params


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, select)


def main() -> None:
    """Read errors in the omitted calibration set using a fixed deep support budget."""
    p = anchor.parser(RULES)
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = (Path(__file__), Path(__file__).with_name("study_selective_order.py"))
    anchor.evaluate(args, tuple(_basis()), _outputs, files)


if __name__ == "__main__":
    main()
