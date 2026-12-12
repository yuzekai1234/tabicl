"""A800: python -m pytest tests/test_selective_caps.py."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import report_selective_caps as caps


def test_caps_can_only_use_size():
    data = []
    for n in (16384, 16385, 32768, 32769, 634460):
        for size in ["full", "f25", *map(str, caps.SIZES)]:
            k = {"full": n, "f25": (n + 3) // 4}.get(size, size)
            point = caps.FULL if size == "full" else caps.PREFIX + size
            base = {key: str(n) for key in caps.scale.KEYS}
            data.append(dict(**base, n=n, point=point, k=int(k), support_slots=int(k),
                             contexts=1, probes=0, selection_sha=f"{int(k):064x}"))
    raw = pd.DataFrame(data)
    held = caps._choose(raw)
    for rule, value in (("cap4096", 4096), ("cap8192", 8192), ("floor8192", 8192)):
        group = held[held.point == rule]
        operation = np.minimum if rule.startswith("cap") else np.maximum
        assert np.array_equal(group.k, operation((group.n + 3) // 4, value))
    other = caps._choose(raw.assign(auc=0, cold_ms=1.e9))
    assert held.measured.equals(other.measured)
    with pytest.raises(ValueError):
        caps._choose(raw[raw.point != caps.PREFIX + "8192"])
    with pytest.raises(ValueError):
        caps._policy(pd.Series([1024]), "quarter")
