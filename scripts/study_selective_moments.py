"""Non-learned controls for sparse transfer into the fixed single context.

    GPUS=0,1,2,3,4,5,6,7 RUNNER=study_selective_moments bash scripts/study_selective.sh a84_transfer \
        --max_train 32768 --max_test 2048 --profiles 1/4 1/2 --balance_jobs
    python scripts/study_selective_anchor.py --name a84_transfer --summary st84_transfer

Never select rows using the query set. The count control adds log represented
mass to each key while keeping the backbone's native K-dependent SSMax scale.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

import study_selective_anchor as anchor
from tabicl._model._anchor_memory import AnchorMoments, Assignment, assign_omitted
from tabicl._model.learning import ICLearning


# ---- One update to the real anchors
MODES = ("count", "feature", "both", "small", "shuffled")


def weighted_logits(
    predictor: ICLearning, support: Tensor, query: Tensor, counts: Tensor, classes: int,
) -> Tensor:
    """The sole change to each attention score is the logarithm of the key mass."""
    k = support.size(1)
    if counts.shape != support.shape[:2] or predictor.training:
        raise ValueError("Expected evaluation mode with nonnegative anchor weights")
    bias = F.pad(counts.float().log(), (0, -k % 8))[:, :k]
    states = torch.cat((support, query), dim=1)
    for block in predictor.tf_icl.blocks:
        states = block(states, train_size=k, key_padding_mask=bias)
    result = states[:, k:]
    if predictor.norm_first:
        result = predictor.ln(result)
    return predictor.decoder(result)[:, :, :classes].float()


def assignment(view: anchor.View, ids: Tensor, seed: int, source: str) -> Assignment:
    """Route through the feature space or target-aware support keys."""
    x = view.x[None, :len(view.y)] if source == "raw" else view.keys
    return assign_omitted(x, ids[None], seed)


def moments(view: anchor.View, ids: Tensor, edges: Assignment) -> AnchorMoments:
    """Use the exact unmodified labeled anchor embedding as the residual baseline."""
    with torch.autocast(view.x.device.type, enabled=view.precision != "fp32"):
        labels = view.predictor.y_encoder(view.y[None])
    info = AnchorMoments.build(view.keys, view.y[None], labels, ids[None], edges, view.clf.n_classes_)
    info.active = view.support[:, ids]
    return info


def _methods(
    view: anchor.View,
    ids: Tensor,
    ledger: anchor.DeepLedger,
    unused,
    args: argparse.Namespace,
    seed: int,
) -> Iterator[tuple]:
    score, costs = ledger.measure(lambda: view.deep(view.support[:, ids]))
    yield "global", score, costs, {}
    evidence = view.evidence(ids)
    yield "global_pool", evidence.correction(score[0], "pool", .15)[None], costs, {}
    for source in args.sources:
        edges = assignment(view, ids, seed, source)
        info = moments(view, ids, edges)
        if not torch.allclose(info.counts.sum(1), info.counts.new_tensor([len(view.y)]), rtol=1e-5):
            raise ValueError("Sparse support mass is not conserved")
        extra = dict(
            fanout=edges.weights.size(-1), edges=edges.weights.numel(),
            empty=float((info.counts == 1).float().mean()), count_max=float(info.counts.max()),
            purity=float(info.scalars[:, :, 3].mean()),
        )
        for mode in args.modes:
            if mode == "count":
                def run() -> Tensor:
                    with torch.autocast(view.x.device.type, enabled=view.precision != "fp32"):
                        out = weighted_logits(view.predictor, info.active, view.queries, info.counts, view.clf.n_classes_)
                    return out / view.clf.softmax_temperature

                out, costs = ledger.measure(run)
            else:
                context = moments(view, ids, edges.shuffle(seed + 1)) if mode == "shuffled" else info
                strength = .25 if mode == "small" else .5
                h = context.blend(strength, 0. if mode == "feature" else strength)
                out, costs = ledger.measure(lambda: view.deep(h))
            yield source + "_" + mode, out, costs, extra


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None)


def main() -> None:
    """Compare the same selection and logits under each sparse assignment rule."""
    p = anchor.parser()
    p.add_argument("--sources", nargs="+", choices=["raw", "keys"], default=["raw", "keys"])
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    methods = ("global", "global_pool", *(f"{s}_{m}" for s in args.sources for m in args.modes))
    anchor.evaluate(args, methods, _outputs, (Path(__file__),))


if __name__ == "__main__":
    main()
