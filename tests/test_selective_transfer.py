"""A800: python -m pytest tests/test_selective_transfer.py (metadata only)."""

import argparse
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark_selective_scale as scale
import queue_selective_transfer as transfer


# ---- Dry plans and one-shard-per-table identity
def _example() -> argparse.Namespace:
    return argparse.Namespace(
        name="suite", suites=["talent", "tabarena"], cases=["l/16384/0", "m/8193/16383"], devices=[0, 1],
        points=["dense/1/0", "a1_sample_codeslooboth_4096_first/1/f25"], mode="amp",
        timed=True, preloaded=False, sample_seeds=[17], repeats=3,
    )


def test_assignment(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "RESULTS", tmp_path)
    monkeypatch.setattr(transfer, "LOGS", tmp_path)
    monkeypatch.setattr(scale, "RESULTS", tmp_path)
    folder = tmp_path / transfer.CATALOG
    folder.mkdir()
    # Include a tie and an ineligible problem.
    records = [
        dict(suite=suite, dataset=f"fake_{i}", native_classes=i != 3, support=n, splits=splits,
             query=512, features=11)
        for suite, splits in (("talent", 1), ("tabarena", 3))
        for i, n in enumerate([16400, 16400, 12000, 100000, 32000])
    ]
    pd.DataFrame(records).to_csv(folder / "tables.csv", index=False)
    args = _example()
    tasks = transfer._cases(args)
    assert len(tasks) == 8
    assert len({(job[1], job[2]) for job in tasks}) == 8
    assert [t[0] for t in tasks] == sorted([t[0] for t in tasks], reverse=True)
    for _, name, shard, cmd, dataset, n in tasks:
        assert cmd[cmd.index("--name") + 1] == name
        assert "--timed" in cmd and "--preloaded" not in cmd
        cfg = argparse.Namespace(
            catalog=transfer.CATALOG, suite=cmd[cmd.index("--suite") + 1], train_cap=0,
            min_train=int(cmd[cmd.index("--min_train") + 1]), max_native=int(cmd[cmd.index("--max_native") + 1]),
            datasets=None, shard=shard, shards=int(cmd[cmd.index("--shards") + 1]),
        )
        actual, = scale._work(cfg)
        assert (dataset, n) == (actual["dataset"], actual["support"])
    assert not (tmp_path / args.name).exists()


@pytest.mark.parametrize("cases", [
    ["x/20/30", "y/30/0"], ["x/2/10", "x/11/20"], ["../1/100"], ["x/100/10"], ["x/0/0"],
])
def test_reject_ambiguous_grid(cases):
    with pytest.raises(ValueError):
        transfer._bands(cases)


def test_reject_mixed_roles():
    args = _example()
    args.suites.append("longdev")
    with pytest.raises(ValueError):
        transfer._cases(args)
