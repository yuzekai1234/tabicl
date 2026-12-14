"""Use all 12 predeclared two-digit tables for a separate, fixed-reduction sensitivity report.

    python scripts/report_rars_value.py --fixed-codes --out results/value/fixed/report
    python scripts/report_rars_compact.py --fixed-codes --primary results/value/fixed/report \
        --out results/value/fixed/compact_report

All other draws and all arithmetic costs must agree. The primary record of the
original evaluation always remains intact. The projection diagnostic is for
single-digit tasks only and retains its original Gram matrices.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from _rars_value_ledger import AUX, KEYS, MAIN, METRICS, SEEDS, _values


# ---- Verify the full set under an invariant predicate before attaching secondary metrics
def attach(
    draws: pd.DataFrame, root: Path, phases: tuple[str, ...], extra: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Join the complete secondary run using hashes for every identity, and report the difference."""
    index = draws.index[draws.c > 10]
    if len(index) != 36 or draws.loc[index, "idx"].nunique() != 12:
        raise ValueError("All 12 coded tasks and 3 trials are required")
    out, audit = draws.copy(), []
    for parent in phases:
        expected = dict(main=tuple(k for k in MAIN if k not in ("full", "full_sparse")),
                        access=("raw", *AUX), compact=("raw", *extra))[parent]
        rows = []
        for idx in sorted(draws.loc[index, "idx"].unique()):
            meta = json.loads((root / "fixed" / parent / f"{idx}.json").read_text())
            if tuple(d["trial"] for d in meta["rows"]) != SEEDS:
                raise ValueError("Mismatch in coded trial roster")
            for draw in meta["rows"]:
                row = {**meta["meta"], **draw}
                record = {k: row[k] for k in [*KEYS, "idx", "features", "trial", "seed", "k", "assigned",
                                               "folds", "code", "raw_hash"]}
                trace = _values(draw["official"], expected)
                if parent == "compact":
                    for name in METRICS:
                        trace.pop("raw_" + name)
                rows.append(dict(**record, **trace))
                for arm, diffs in draw["difference"].items():
                    audit.append(dict(**record, parent=parent, arm=arm, **draw["drift"].get(arm, {}),
                                      **{f"diff_{m}": v for m, v in diffs.items()}))
        fields = pd.DataFrame(rows)
        keys = list(record)
        selected = out.loc[index].reset_index(names="position")[["position", *keys]]
        aligned = selected.merge(fields, on=keys, validate="1:1").set_index("position").sort_index()
        if len(aligned) != 36:
            raise ValueError("Missing fixed-order draw")
        for col in trace:
            values = aligned[col]
            if not np.isfinite(values.to_numpy()).all():
                raise ValueError("Nonfinite value")
            if col.startswith(("raw_", "initial_", "prior_", "direct_")):
                if not np.allclose(out.loc[values.index, col], values, rtol=0., atol=1.e-14):
                    raise ValueError(("Changed input control", col))
            out.loc[values.index, col] = values
    if not out.loc[out.c <= 10].equals(draws.loc[draws.c <= 10]):
        raise ValueError("Single-head result changed")
    return out, pd.DataFrame(audit)
