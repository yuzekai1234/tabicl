"""A800: python -m pytest tests/test_selective_shallow_flops.py."""

from pathlib import Path
import sys

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _selective_shallow_flops import ReaderMeter
from tabicl._model._anchor_fold import FoldPrior
from tabicl._model._anchor_posterior import RowMessage


# ---- Independent hand counts and actual one-bank operations
def test_mixed_contractions_and_solves():
    x = torch.arange(30.).reshape(6, 5)
    meter = ReaderMeter()
    with meter.phase("index"):
        x @ x.T
        x @ x[0]
        x[1] @ x[0]
        torch.addmm(torch.ones(6, 6), x, x.T, alpha=2)
        torch.linalg.solve_ex(torch.eye(5), x.T)
    report = meter.report()["stages"]["index"]
    assert report["matmul"] == 2 * (6 * 5 * 6 * 2 + 6 * 5 + 5)
    assert report["scalar"] == 72
    assert report["solve"] == round(2 * 125 / 3 + 2 * 25 * 6)
    assert not report.get("other_linalg_calls", 0)


def _run(device: str, trees: bool = False) -> ReaderMeter:
    g = torch.Generator().manual_seed(63)
    x = torch.randn(903, 4, generator=g).to(device)
    y = torch.randint(0, 3, (903,), generator=g).to(device)
    h = torch.randn(1, 203, 16, generator=g).to(device)
    meter = ReaderMeter()
    with meter.hooks():
        with meter.phase("prepare"):
            bank = FoldPrior.fit(x[:700], y[:700], 3, 5, "wide" if trees else "none",
                                 1, (x[700:-13], y[700:-13]))
        with meter.phase("query"):
            z = bank.read(x[700:], 190)
        with meter.phase("write"):
            msg = RowMessage(z, 190, .5, None, bank.order)
            msg(h)
    return meter


def test_fold_exclusions_padding_metric_and_projection():
    meter = _run("cpu")
    report = meter.report()
    counts = report["total"]
    stages = report["stages"]
    assert stages["support"]["ivf_rows"] == 190
    assert stages["query"]["ivf_rows"] == 13
    assert counts["centroid_scores"] == 2 * 203
    assert counts["list_slots"] == 890 * 203
    assert counts["packed_slots"] == 445 * 32 * (13 + 2)
    assert counts["pad_flops"] == 2 * 8 * (counts["packed_slots"] - counts["list_slots"])
    assert stages["project"]["matmul"] == 4 * 13 * 16 * 3
    assert stages["write"]["matmul"] == 2 * (380 * (16 * 16 + 16 * 3) + 3 * 3 * 16 * 3 + 190 * 16 * 3 * 2)
    assert stages["calibrate"]["solve"] > 0 and stages["metric"]["matmul"] > 0
    assert not counts.get("other_linalg_calls", 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Need graph capture")
def test_tree_replay_charge_same_as_eager():
    cpu, gpu = _run("cpu", True), _run("cuda", True)
    for obj in (cpu, gpu):
        tree = obj.data["tree"]
        assert tree["softmax_items"] == 32 * 700 * 3
        assert tree["hist_visits"] == 32 * 8 * 4 * 700
        assert tree["tree_routes"] == 32 * 8 * 700
        assert tree["scatter_items"] == (4 * 8 + 1) * 700 * 6 * 32
    assert cpu.data["tree"]["scalar"] == gpu.data["tree"]["scalar"]
