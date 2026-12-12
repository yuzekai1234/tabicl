"""Audit the incremental class information at query states along one K-row trajectory.

    RUNNER=study_selective_press GPUS=3,4,5,6,7 bash scripts/study_selective.sh a151_ridge \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a151_ridge --summary st151_ridge

Record states during one complete forward. All diagnostic readouts are
charged for the full trajectory. Each regressor sees the probe labels of
other rows, and the final calibration always uses the held-out estimates.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor
from _selective_press import features
from _selective_tangent import decode

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
import study_selective_path as path
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Query signal probes
LAYERS = (0, 3, 6, 8, 9, 10, 11, 12)
EXTRA = ("linear", "loglinear", "error")
MODES = ("base", "read", "all", "residuals", "slopes") + tuple(
    f"l{i}{suffix}" for i in LAYERS for suffix in ("linear", "early", "aug", "late", "error")
)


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
    groups = path.LOCAL if args.local else path.ALL
    states = {0: hidden[0, k:].clone()}

    def observe(layer: int):
        def collect(module, inputs, out: Tensor) -> None:
            if out.shape != hidden.shape or layer in states:
                raise ValueError("Expected a single complete hidden sequence at each block")
            states[layer] = out[0, k:].clone()
        return collect

    def run() -> Tensor:
        with torch.autocast(x.device.type, enabled=amp):
            return read_context(model, active, hidden[:, k:], c)[0] / temperature

    with ExitStack() as stack:
        for j, block in enumerate(model.tf_icl.blocks, 1):
            if j in LAYERS:
                stack.callback(block.register_forward_hook(observe(j)).remove)
        scores, cost = ledger.measure(run)
    yield "base", scores[p:], cost
    plain = visible.basis(scores)
    yield "read", fair._read(plain, truth, groups, args.penalty), cost
    bundle = {}
    for layer in LAYERS:
        h = states.pop(layer)
        early = scores if layer == 12 else decode(model, h, c, temperature)
        # For an actual early-exit prediction, all terms including the regression
        # errors have to be built from this intermediate decoder.
        a = features(h, truth, early, c, args.ridge)
        b = a if layer == 12 else features(h, truth, scores, c, args.ridge)
        early_pair = visible.basis(early)
        yield f"l{layer}linear", a["linear"][p:], cost
        yield f"l{layer}early", fair._read(early_pair, truth, groups, args.penalty), cost

        def with_features(pair: tuple[dict, dict], values: dict, prefixes: tuple[str, ...]) -> Tensor:
            cal = pair[0] | {key: value[:p] for key, value in values.items()}
            test = pair[1] | {key: value[p:] for key, value in values.items()}
            return fair._read((cal, test), truth, (*groups, *prefixes), args.penalty)

        yield f"l{layer}aug", with_features(early_pair, a, EXTRA), cost
        yield f"l{layer}late", with_features(plain, b, EXTRA), cost
        yield f"l{layer}error", with_features(plain, b, ("error",)), cost
        bundle.update({key + str(layer): value for key, value in b.items()})
    yield "all", with_features(plain, bundle, EXTRA), cost
    yield "residuals", with_features(plain, bundle, ("error",)), cost
    yield "slopes", with_features(plain, bundle, ("linear",)), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def main() -> None:
    """Compare held-out internal classifiers and residuals."""
    parser = path.parser()
    parser.add_argument("--ridge", type=float, default=1.)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    files = Path(__file__), Path(fair.__file__), Path(path.__file__), Path(__file__).with_name("_selective_press.py")
    anchor.evaluate(args, MODES, _outputs, files + (Path(__file__).with_name("_selective_tangent.py"),))


if __name__ == "__main__":
    main()
