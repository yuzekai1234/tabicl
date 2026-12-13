"""Compare a moment-preserving transport to the residual pullback at the same K.

    python scripts/study_selective_turn.py --name probe --collection followup --devices 0 \
        --profiles 4 --seeds 17 --kinds union --rules resolution turn tangent reverse --execute
    python scripts/report_selective_flops.py --name probe --summary check_probe
"""

from contextlib import contextmanager
from typing import Iterator
from unittest.mock import patch

from torch import Tensor

import _selective_flop_context as work
import _selective_rotation as rotation
from _selective_experiment import launch
from _selective_shallow_flops import ReaderMeter


# ---- Keep the baseline reader and the explicit K and Q ledgers
PREVIOUS = work._write
RULES = ("resolution", "variance", *rotation.RULES)


def _write(ctx: work.Context, scores: Tensor, order: Tensor, rule: str) -> tuple[Tensor, dict]:
    if rule not in rotation.RULES:
        return PREVIOUS(ctx, scores, order, rule)
    meter = ReaderMeter()
    delta = rotation._turn(ctx.hidden, scores, order, rule, meter)
    return delta, meter.report()


@contextmanager
def _session() -> Iterator[None]:
    with patch.object(work, "_write", _write):
        yield


if __name__ == "__main__":
    launch(__file__, __doc__, writes=RULES, modules=(rotation,), session=_session)
