"""A800 checks for the offline review export. No model inference or target access."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from report_rars_review import ROUTES, TEMPLATE, _gain, _index, _page, _path


def test_safe_serialization() -> None:
    raw = [dict(name="</script><body>危险 & test", metric=.8)]
    encoded = _page("__RARS_DATA__", raw, True)
    assert json.loads(encoded)["items"] == raw
    assert not any(token in encoded for token in ("<", ">", "&"))
    text = _page(TEMPLATE.read_text(encoding="utf-8"), raw, False)
    assert "</script><body>" not in text and "__RARS_DATA__" not in text and text.count("</script>") == 2
    assert not any(s in text for s in ("<script src=", "fetch(", "XMLHttpRequest", "window.open("))
    with pytest.raises(ValueError):
        _page("A", raw, True)
    with pytest.raises(ValueError):
        _page("__RARS_DATA__", [dict(value=float("nan"))], True)


@pytest.mark.parametrize("metric,expected", [("auc", .1), ("acc", 10.), ("logloss", -.1), ("rmse", -20.), ("r2", .1)])
def test_measure_units(metric: str, expected: float) -> None:
    row = {name: 0. for name in ROUTES}
    row.update(donor="w0", metric=metric, off=.5, on=expected, phi_r=expected, need_a=expected)
    result = _path(row, "w0", metric, .5, .6)
    assert result["on"] == pytest.approx(_gain(metric, .5, .6))
    with pytest.raises(ValueError):
        _path(row, "w1", metric, .5, .6)
    with pytest.raises(ValueError):
        _path(dict(row, phi_v=.05), "w0", metric, .5, .6)
    with pytest.raises(ValueError):
        _path(dict(row, off=.6), "w0", metric, .5, .6)
    with pytest.raises(ValueError):
        _index([row, row], ("donor", "metric"))
