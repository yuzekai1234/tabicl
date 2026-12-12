"""Balance scarce class coverage versus prior distortion at constant K.

    RUNNER=study_selective_allocation GPUS=0,1,2,3,4,5,6,7 bash scripts/study_selective.sh a118_power \
        --profiles 1/4 1/2 --sample_seeds 17 71 209 --balance_jobs
    python scripts/study_selective_anchor.py --name a118_power --summary st118_power

Use the same readouts as the class floor study and preserve its probes.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

from torch import Tensor

import study_selective_anchor as anchor
from study_selective_floor import OUTPUTS, _methods
from tabicl._model._anchor_allocation import power_quota
from tabicl._model._anchor_floor import class_floor
from tabicl._model._anchor_policy import AnchorPlan


# ---- Absolute minimum, empirical frequencies, and capped power laws
POWERS = {"equal": 0., "quarter": .25, "sqrt": .5, "threequarter": .75, "proportional": 1.}
RULES = ("guided", "floor2048", *POWERS)


def _choose(view: anchor.View, k: int, seed: int, selection: str, args: argparse.Namespace) -> Tensor:
    n, c = len(view.y), view.clf.n_classes_
    plan = AnchorPlan.build(view.x[:n], view.y, c, k, seed, args.limit, args.base)
    if selection == "guided":
        return plan.ids
    if selection == "floor2048":
        return class_floor(view.y, plan.ids, plan.probes, c, seed, 2048)
    return power_quota(view.y, plan.ids, plan.probes, c, seed, POWERS[selection])


def _outputs(args: argparse.Namespace, batch: tuple, trials: list[int]) -> Iterator[tuple]:
    return anchor._outputs(args, batch, trials, _methods, lambda a, device: None, _choose)


def main() -> None:
    """Run class-prior and active ID controls with the same feature and readout groups."""
    p = anchor.parser(RULES)
    p.set_defaults(selectors=list(RULES), modes=["gated"])
    p.add_argument("--base", choices=["guided", "sample", "impact"], default="guided")
    p.add_argument("--limit", type=int, default=4096)
    p.add_argument("--penalty", type=float, default=24.)
    p.add_argument("--adapt", type=int, default=16)
    args = p.parse_args()
    if args.summary:
        anchor.summarize(args.name, args.summary)
        return
    files = tuple(Path(__file__).with_name("study_selective_" + part + ".py")
                  for part in ("order", "groups", "frequency", "duplicates", "floor", "allocation"))
    anchor.evaluate(args, tuple("gated_" + t for t in OUTPUTS), _outputs, files)


if __name__ == "__main__":
    main()
