"""A800: python -m pytest tests/test_selective_grid_serialization.py."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import queue_selective_interventions as grid


def test_path_checkpoint_launch(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(grid, "LOGS", tmp_path)
    cfg = argparse.Namespace(name="preflight", devices=[0], ckpt=tmp_path / "model.ckpt")

    def fake_worker(device, jobs):
        index, name, _, _ = jobs.get_nowait()
        (tmp_path / name / f"{index}.status").write_text("0")

    monkeypatch.setattr(grid, "_worker", fake_worker)
    plans = [(0, cfg.name, 0, ["python", "test.py"], "suite", "dataset")]
    assert grid._execute(cfg, plans) == 0
    saved = json.loads((tmp_path / cfg.name / "grid.json").read_text())
    assert saved["args"]["ckpt"] == str(cfg.ckpt)
    assert isinstance(cfg.ckpt, Path)
    assert saved["tasks"][0][3] == plans[0][3]
