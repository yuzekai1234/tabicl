"""Inject a supervised memory discrepancy into queries at one frozen ICL layer.

    RUNNER=study_selective_intervention GPUS=3,4,5,6,7 bash scripts/study_selective.sh a144_write \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --selectors floor --encoder first --balance_jobs
    python scripts/study_selective_fair.py --name a144_write --summary st144_write

Use P1 to fit a shallow readout and a ridge projection of the intermediate
neural states. Only P2 can calibrate the final probabilities. K supports
are fixed and never updated from probes. Count all K, P1, P2 and Q states.
The raw, simple fusion and full evidence readouts share the same forward.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

import study_selective_anchor as anchor
import study_selective_attribution as attribution
import study_selective_fair as fair
import study_selective_path as path
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration, _center
from tabicl._model._anchor_groups import RankGroups
from tabicl._model._selective import read_context
from tabicl._model._tiled_context import tiled_rows


# ---- Transfer only the memory signal missing from an internal linear probe
LAYERS = (0, 3, 6, 9, 11)
MODES = ("shallowonly", "original", "base", "basemix", "baselate") + tuple(
    f"l{layer}{suffix}" for layer in LAYERS for suffix in ("raw", "mix", "late")
)


def _transport(
    hidden: Tensor, proposal: Tensor, fit_rows: int, gain: float, ridge: float, inverse_ridge: float,
) -> Tensor:
    """Fit on P1 only. Intervene on P2 and Q independently.

    With zero regularization and full rank on the centered class space,
    X' = X + (S - X W) W^+ has X' W = S at unit gain. Here regularize
    both the learned subspace and its inverse to limit amplification.
    """
    if (hidden.ndim != 2 or proposal.ndim != 2 or not 0 < fit_rows < len(hidden) or len(proposal) != len(hidden)
            or ridge <= 0 or inverse_ridge <= 0):
        raise ValueError("Invalid query transport dimensions or penalties")
    with torch.autocast(hidden.device.type, enabled=False):
        h, s = hidden.float(), proposal.float()
        p = h[:fit_rows]
        x = h - p.mean(0)
        y = s - s[:fit_rows].mean(0)
        a = x[:fit_rows]
        cov = a.T @ a
        cov.diagonal().add_(ridge * cov.diagonal().mean().clamp_min(1e-8))
        w = torch.linalg.solve_ex(cov, a.T @ y[:fit_rows]).result
        gram = w.T @ w
        gram.diagonal().add_(inverse_ridge * gram.diagonal().mean().clamp_min(1e-8))
        back = torch.linalg.solve_ex(gram, w.T).result
        offset = (y[fit_rows:] - x[fit_rows:] @ w) @ back
        output = h[fit_rows:] + gain * offset
        return torch.cat((hidden[:fit_rows], output.to(hidden.dtype)))


def _neural(
    model, active: Tensor, query: Tensor, c: int, amp: bool, proposal: Tensor, split: int, layer: int,
    args: argparse.Namespace,
) -> Tensor:
    """Install a temporary one-layer intervention without skipping a block or making an extra call."""
    k = active.size(1)

    def replace_state(module, inputs: tuple, kwargs: dict) -> tuple[tuple, dict]:
        state = inputs[0] if inputs else kwargs["q"]
        if state.ndim != 3 or len(state) != 1 or state.size(1) != k + len(proposal) or kwargs["train_size"] != k:
            raise ValueError("Expected one context and its complete query sequence")
        new = _transport(state[0, k:], proposal, split, args.gain, args.ridge, args.inverse_ridge)
        updated = torch.cat((state[:, :k], new[None]), dim=1)
        return ((updated, *inputs[1:]), kwargs) if inputs else (inputs, kwargs | {"q": updated})

    handle = None
    if layer >= 0:
        handle = model.tf_icl.blocks[layer].register_forward_pre_hook(replace_state, with_kwargs=True)
    try:
        with torch.autocast(query.device.type, enabled=amp):
            return read_context(model, active, query, c)[0]
    finally:
        if handle is not None:
            handle.remove()


# ---- Independent readout calibration and paired controls
def _methods(
    args: argparse.Namespace, clf, x: Tensor, y: Tensor, seed: int, ids: Tensor, probes: Tensor,
    ledger: anchor.DeepLedger, teacher: Tensor, dense_cost: dict,
) -> Iterator[tuple]:
    n, c, k, p = len(y), clf.n_classes_, len(ids), len(probes)
    bank, query, truth = x[:n], x[n:], y[probes]
    split = p // 2
    index = RetrievalCalibration.fit(bank, y, c, ids, probes, seed, args.adapt, True, args.representation)
    source = RankGroups.fit(bank, y, c, ids, probes, seed)
    target = torch.cat((bank[ids], bank[probes], query))
    visible = path.Evidence.fit(index, fair._order(index, seed), probes, query, seed, args.budget, args.penalty)
    col = clf.model_.col_embedder
    width = col.feature_group_size if col.feature_group else 1
    extra = next(a for tag, a in attribution._inputs(source, source.y, target, k, width, seed) if tag == "both")
    hidden = tiled_rows(clf.model_, target[None], y[ids][None], clf.inference_config_, args.encoder, extra_groups=extra)
    model, amp = clf.model_.icl_predictor, clf.inference_config_.ICL_CONFIG.use_amp
    with torch.autocast(x.device.type, enabled=amp):
        active = model.prepare_repr_cache(hidden[:, :k].clone(), y[ids][None])

    prior = _center((torch.bincount(y[index.visible].long(), minlength=c) + 1.).log())
    a, b = visible.basis(prior.expand(len(target) - k, -1))
    shallow = Calibration.fit(a, truth[:split], path.ALL, args.penalty)
    fixed = torch.cat((shallow.apply(a), shallow.apply(b)))
    yield "shallowonly", fixed[p:], fair._cost(depth=len(dense_cost["calls"]))
    proposal = _center(fixed)
    if args.target in ("posterior", "labels"):
        proposal = proposal.softmax(1)
        if args.target == "labels":
            proposal[:split] = F.one_hot(truth[:split].long(), c).float()
    if args.shuffle:
        gen = torch.Generator(device=x.device).manual_seed(seed + 311)
        proposal[:split] = proposal[torch.randperm(split, generator=gen, device=x.device)]

    for layer in (-1, *LAYERS):
        def run() -> Tensor:
            z = _neural(model, active, hidden[:, k:], c, amp, proposal, split, layer, args)
            return z / clf.softmax_temperature

        scores, cost = ledger.measure(run)
        if layer < 0:
            yield "original", visible.apply(scores), cost
        name = "base" if layer < 0 else f"l{layer}"
        yield name if layer < 0 else name + "raw", scores[p:], cost
        fit, test = visible.basis(scores)
        # Slicing before calibration is required because Calibration.fit uses a prefix.
        pair = {key: v[split:] for key, v in fit.items()}, test
        pair[0]["memory"] = fixed[split:p]
        pair[1]["memory"] = fixed[p:]
        yield name + "mix", fair._read(pair, truth[split:], ("memory",), args.penalty), cost
        yield name + "late", fair._read(pair, truth[split:], path.ALL, args.penalty), cost


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return fair._outputs(args, batch, trials, _methods, attribution._plan)


def main() -> None:
    """Fit one supervised projection per independent treatment."""
    parser = path.parser()
    parser.add_argument("--target", choices=["logits", "posterior", "labels"], default="logits")
    parser.add_argument("--gain", type=float, default=1.)
    parser.add_argument("--ridge", type=float, default=1.)
    parser.add_argument("--inverse_ridge", type=float, default=.05)
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()
    if args.summary:
        fair.summarize(args.name, args.summary)
        return
    anchor.evaluate(args, MODES, _outputs, (Path(__file__), Path(fair.__file__), Path(path.__file__)))


if __name__ == "__main__":
    main()
