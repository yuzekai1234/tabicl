"""Run the reference arms without consulting outer outcomes.

    PYTHONPATH=src:.:scripts python scripts/run_rars_reference.py --out frozen_regression

Launch one process per device. With four devices use --worker 0 (or 1, 2,
3) --workers 4 and set CUDA_VISIBLE_DEVICES separately in each shell.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterator

import numpy as np

from _rars_reg_data import Table, Task
from _rars_reg_model import Frozen, stages, views
from _rars_reg_run import Prediction, arguments, requested, run


# ---- Shared prefix for the measurement only. Each method pays for that prefix.
def reference(
    engine: Frozen,
    table: Table,
    task: Task,
    part: str,
    protocols: list[str],
) -> Iterator[tuple[str, Prediction]]:
    """Full and Localized PT both see the complete official support in order."""
    if part != "reference":
        raise ValueError(part)
    ids = np.arange(len(table.y))
    for protocol in protocols:
        sums = {arm: np.zeros(len(table.query)) for arm in ("full", "localized")}
        bills = {arm: Counter() for arm in sums}
        features = []
        for view in views(table, ids, requested(task, protocol)):
            ctx = engine.encode(view)
            features.append(view.x.size(1))
            sums["full"] += ctx.predict()
            bills["full"].update(stages(ctx.bill))
            local, charge = ctx.localized()
            bills["localized"].update(charge)
            sums["localized"] += local
            del ctx
        means = {k: v / len(features) for k, v in sums.items()}
        yield protocol, Prediction(ids, means, bills, features, dict(neighbors=min(len(ids), 32)))


if __name__ == "__main__":
    options = arguments(__doc__).parse_args()
    run(options, ("reference",), reference, ("run_rars_reference.py",), dict(neighbors=32))
