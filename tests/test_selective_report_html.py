"""A800: python -m pytest tests/test_selective_report_html.py."""

from html.parser import HTMLParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import render_selective_report as render


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.hrefs = []
        self.scripts = 0

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            self.ids.append(values["id"])
        if "href" in values:
            self.hrefs.append(values["href"])
        self.scripts += tag == "script"


def test_plot_includes_each_table_and_escapes_names():
    rows = pd.DataFrame(dict(dataset=["<script>", "text\" & >", "many"], d_auc=[-5., 1., .01],
                             log_speed_full=np.log([.3, 3, 20.])))
    markup = render._plot(rows, "p1")
    links = Links()
    links.feed(markup)
    assert links.scripts == 0 and links.hrefs == ["#p1-r0", "#p1-r1", "#p1-r2"]
    assert "nan" not in markup and "inf" not in markup and "&lt;script&gt;" in markup


@pytest.mark.parametrize("delta", [.02, -.05, -.7])
def test_audited_units_and_absent_reference(delta):
    data = dict(
        dataset=["a", "b"], n=40., q=4., k=10., summaries=0., updates=120., query_updates=48.,
        d_auc=[delta, 0.], d_logloss=0., log_speed_full=[0., 1.], within_10pct_matched=False,
        within_10pct_d_auc=np.nan,
    )
    for name, _ in render.CONTROLS:
        for metric in ("d_auc", "d_logloss"):
            data[metric + "_vs_" + name] = 0.
    rows = pd.DataFrame(data)
    stats = rows.mean(numeric_only=True).to_dict()
    stats.update(units=2, speed_full=np.exp(.5), worst=min(delta, 0.), losses_05=int(delta < -.5),
                 slower=0, within_10pct_units=0, affordable_units=0, same_slots_units=0)
    render._check(rows, pd.Series(stats))
    assert render._times(pd.Series(stats)).count("—") == 12
    with pytest.raises(ValueError):
        render._check(rows.assign(updates=121.), pd.Series(stats))
    with pytest.raises(ValueError):
        render._check(rows, pd.Series(stats | dict(speed_full=1.)))


def test_absent_values():
    assert render._number(None) == render._number(float("nan")) == "—"
    assert render._number(-.0567) == "-0.057"
