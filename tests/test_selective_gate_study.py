"""Guard the inference-time gate controls and allowed checkpoint identifiers."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_posterior import Pullback


def test_gate_fixed_readout(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_gate import BASE, GRID, Evidence, _fixed

    gen = torch.Generator().manual_seed(48)
    h, z = torch.randn(90, 12, generator=gen), torch.randn(90, 4, generator=gen)
    y = torch.randint(4, (61,), generator=gen)
    prior = torch.bincount(y, minlength=4) + 3
    evidence = Evidence.from_table(h, z, y, prior)
    model = Pullback.fit(h[:len(y)], z[:len(y)])
    assert not _fixed(evidence, *BASE["base"]).any()
    torch.testing.assert_close(_fixed(evidence, *BASE["fixed"]), .5 * model.message(h, z))
    torch.testing.assert_close(_fixed(evidence, *GRID["add"]), .5 * model.message(h, z, "lift"))
    torch.testing.assert_close(_fixed(evidence, *GRID["replace"]), model.message(h, z))


def test_study_weight_name_is_local(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from study_selective_gate import CHECKPOINTS, _spec

    assert _spec("a177_gate/96") == ("a177gates96", CHECKPOINTS / "a177_gate/step-96.ckpt")
    for name in ("/tmp/a177/11", "../gate/96", "foo/0", "gate/../1", "alpha"):
        with pytest.raises(ValueError):
            _spec(name)
