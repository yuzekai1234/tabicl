"""Compare support-only trust rules on one fixed set of probes and real deep keys.

    RUNNER=study_selective_trust GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a98_trust \
        --profiles 1/4 1/2 --selectors impact sample --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a98_trust --summary st98_trust

No candidate screening needs production logits. All strategies reuse one
deep forward and a shared set of shallow lookups. Test timing separately.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import Tensor

import study_selective_anchor as anchor
from study_selective_calibration import predict
from study_selective_fair import _order, _terms
from study_selective_order import select
from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration
from tabicl._model._anchor_order import reserve
from tabicl._model._anchor_trust import DeletionRisk, interpolate, trust_weight


# ---- Paired support evidence
MIX = ("pool", "delta", "pair")
CANDIDATES = (("pair",), ("pool", "delta"), MIX)
POLICIES = ("any", "one", "two", "soft")
HEADS = ("multi0", "multi1", "multi2")
FIXED = (96, 384, 1536)


def _methods(
    view: anchor.View,
    ids: Tensor,
    ledger: anchor.DeepLedger,
    unused,
    args: argparse.Namespace,
    seed: int,
) -> Iterator[tuple]:
    n = len(view.y)
    probes = reserve(n, len(ids), seed, args.limit, ids.device)
    cal, test, costs = predict(view, ids, probes, ledger)
    y = view.y[probes]
    index = RetrievalCalibration.fit(view.x[:n], view.y, view.clf.n_classes_, ids, probes, seed, args.adapt, True)
    order = _order(index, seed)
    fit, query = _terms(index, order, probes, view.x[n:], cal, test)
    base = DeletionRisk.assess(fit, y, ("empty",))
    candidates = [base, *(DeletionRisk.assess(fit, y, keys) for keys in CANDIDATES)]
    values = torch.stack([torch.stack(model.compare(base)) for model in candidates])
    means, errors = values.T
    detail = dict(probes=len(probes), paired=values.tolist(), first=order.first, second=order.second,
                  optimism=[float(c.optimism.sum()) for c in candidates])
    yield "subset", test[None], costs, detail
    yield "temp", base.fit.apply(query)[None], costs, detail
    yield "conditional", candidates[-1].fit.apply(query)[None], costs, detail
    for strength in FIXED:
        model = Calibration.fit(fit, y, MIX, float(strength))
        yield "penalty" + str(strength), model.apply(query)[None], costs, detail
    for policy in POLICIES:
        alpha = trust_weight(means[-1], errors[-1], policy)
        model = interpolate(base.fit, candidates[-1].fit, alpha)
        yield policy, model.apply(query)[None], costs, detail | dict(alpha=float(alpha))
    for mult, name in enumerate(HEADS):
        choice = int((means - mult * errors).argmax())
        model = candidates[choice].fit
        yield name, model.apply(query)[None], costs, detail | dict(choice=choice)


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, select)


def main() -> None:
    """Evaluate the paired gain rules on the same three support seeds."""
    p = anchor.parser()
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--adapt", type=int, default=16)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    sources = (Path(__file__), *(Path(__file__).with_name(f"study_selective_{name}.py")
                                 for name in ("order", "calibration", "fair")))
    modes = ("subset", "temp", "conditional", *("penalty" + str(f) for f in FIXED), *POLICIES, *HEADS)
    anchor.evaluate(args, modes, _outputs, sources)


if __name__ == "__main__":
    main()
