"""Calibration inside support rows only, with all extra deep work charged."""

from pathlib import Path

import pytest
import torch

from tabicl._model._anchor_calibration import Calibration, RetrievalCalibration, heldout


def test_calibration_has_no_label_self_access():
    torch.manual_seed(2)
    x, y = torch.randn(512, 7), torch.randint(0, 3, (512,))
    ids = torch.arange(120)
    probes = heldout(ids, 512, 17, 42)
    torch.testing.assert_close(heldout(ids, 512, 17, 42), probes)
    assert len(probes) == 42 and len(set(probes.tolist()) & set(ids.tolist())) == 0
    logits = torch.randn(len(probes), 3)

    def terms(labels):
        bank = RetrievalCalibration.fit(x, labels, 3, ids, probes, 77, 3, True)
        return bank.terms(x[probes], logits, True)

    observed = terms(y)
    y2 = y.clone()
    y2[probes] = (y[probes] + 1) % 3
    torch.testing.assert_close(observed, terms(y2))
    with pytest.raises(ValueError, match="separate"):
        RetrievalCalibration.fit(x, y, 3, ids, ids[:1], 77, 0, False)


def test_calibration_uses_only_probe_targets_and_per_query_inputs():
    torch.manual_seed(5)
    x, y = torch.randn(384, 4), torch.randint(0, 3, (384,))
    ids = torch.arange(100)
    probes = heldout(ids, len(y), 8, 70)
    index = RetrievalCalibration.fit(x, y, 3, ids, probes, 8, 0, True)
    basis = index.terms(x[probes], torch.randn(len(probes), 3), True)
    fit = Calibration.fit(basis, y[probes], ("axis", "pool", "delta", "new"))
    query, score = torch.randn(17, 4), torch.randn(17, 3)
    alone = fit.apply(index.terms(query[:4], score[:4]))
    together = fit.apply(index.terms(query, score))
    torch.testing.assert_close(alone, together[:4])
    assert len(fit.names) == 17 and torch.isfinite(fit.weights).all()


def test_multiclass_readout_permutation_and_improvement():
    torch.manual_seed(67)
    y = torch.randint(0, 4, (120,))
    strong = torch.nn.functional.one_hot(y, 4).float()
    terms = {"deep": torch.randn(120, 4), "pool1": strong}
    fit = Calibration.fit(terms, y, ("pool",))
    logits = fit.apply(terms)
    loss = torch.nn.functional.cross_entropy
    assert loss(logits, y) < loss(terms["deep"], y) and fit.weights[1] > 0
    changed = {k: v.roll(1, 1) for k, v in terms.items()}
    permuted = Calibration.fit(changed, (y + 1) % 4, ("pool",))
    torch.testing.assert_close(permuted.apply(changed), logits.roll(1, 1))


def test_ledger_tracks_extra_predictions(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import study_selective_anchor as study

    record = dict(strategy="calibration", probes=4, calls=[1], support=[10], summary=[0],
                  query=[7], pairs=[100], query_pairs=[70])
    costs = study._verify(record, 20, 3, 10)
    assert costs["calibration_updates"] == 4 and costs["total_pairs"] == 170 / 460
    with pytest.raises(ValueError, match="Layer count"):
        study._verify(record | dict(probes=0), 20, 3, 10)
