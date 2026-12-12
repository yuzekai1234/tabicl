"""Probe an internal classifier, read its missing evidence and write the discrepancy.

    RUNNER=study_selective_tangent GPUS=3,4,5,6,7 bash scripts/study_selective.sh a146_move \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a146_move --summary st146_move

A forward hook intercepts the current query state once. P predicts the
shallow combination weights, with its labels absent from both retrieved
and neural features. No final supervised readout follows the intervention.
Intermediate target-only controls are conservatively charged the entire
measured trajectory. They do not establish a speedup for early exits.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor
from _selective_tangent import decode, move

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
import study_selective_path as path
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Keep the complete active context and all probe rows
LAYERS = (3, 6, 8, 9, 10, 11)
MODES = ("base", "read") + tuple(f"l{i}{suffix}" for i in LAYERS for suffix in ("predict", "target", "raw"))


def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k, p = len(y), clf.n_classes_, len(ids), len(probes)
    bank, query, truth = x[:n], x[n:], y[probes]
    index = RetrievalCalibration.fit(bank, y, c, ids, probes, seed, args.adapt, True, args.representation)
    source = RankGroups.fit(bank, y, c, ids, probes, seed)
    target = torch.cat((bank[ids], bank[probes], query))
    budget = "none" if args.local else args.budget
    visible = path.Evidence.fit(index, fair._order(index, seed), probes, query, seed, budget, args.penalty)
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")
    hidden = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra)
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    with torch.autocast(x.device.type, enabled=amp):
        active = model.prepare_repr_cache(hidden[:, :k].clone(), y[ids][None])

    temperature = clf.softmax_temperature
    rng = torch.Generator(device=x.device).manual_seed(seed + 771)
    shuffled = truth[torch.randperm(p, generator=rng, device=x.device)]
    labels = shuffled if args.shuffle else truth
    groups = path.ALL if not args.local else path.LOCAL

    def run() -> Tensor:
        with torch.autocast(x.device.type, enabled=amp):
            return read_context(model, active, hidden[:, k:], c)[0] / temperature

    base, cost = ledger.measure(run)
    yield "base", base[p:], cost
    yield "read", visible.apply(base, groups), cost
    for layer in LAYERS:
        auxiliary = {}

        def intervene(module, inputs: tuple, kwargs: dict) -> tuple[tuple, dict]:
            state = inputs[0] if inputs else kwargs["q"]
            if state.shape != hidden.shape or kwargs["train_size"] != k or auxiliary:
                raise ValueError("Expected one complete and unmodified support prefix")
            with torch.autocast(state.device.type, enabled=False):
                q = state[0, k:]
                initial = decode(model, q, c, temperature)
                a, b = visible.basis(initial)
                fit = Calibration.fit(a, labels, groups, args.penalty)
                desired = fit.apply(b)
                auxiliary.update(predict=initial[p:], target=desired)
                corrected = move(model, q[p:], desired - initial[p:], temperature, args.gain, args.damping, args.limit_norm)
                updated = torch.cat((state[:, :k + p], corrected[None]), dim=1)
            return ((updated, *inputs[1:]), kwargs) if inputs else (inputs, kwargs | {"q": updated})

        handle = model.tf_icl.blocks[layer].register_forward_pre_hook(intervene, with_kwargs=True)
        try:
            scores, cost = ledger.measure(run)
        finally:
            handle.remove()
        yield f"l{layer}raw", scores[p:], cost
        for tag in ("predict", "target"):
            yield f"l{layer}{tag}", auxiliary[tag], cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def main() -> None:
    """Use the frozen decoder geometry for each independent intervention."""
    parser = path.parser()
    parser.add_argument("--gain", type=float, default=1.)
    parser.add_argument("--damping", type=float, default=.05)
    parser.add_argument("--limit_norm", type=float, default=.25)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    files = Path(__file__), Path(fair.__file__), Path(path.__file__), Path(__file__).with_name("_selective_tangent.py")
    anchor.evaluate(args, MODES, _outputs, files)


if __name__ == "__main__":
    main()
