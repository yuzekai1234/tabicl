"""The extension is restricted to single-label references and independent logs."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from audit_rars_openml import Source
import study_rars_openml_constant as ex


# ---- Degenerate training references
def test_exact_single_class() -> None:
    calls, work = [], ex.reader.Work()
    with patch.object(ex, "ORIGINAL", side_effect=AssertionError("unneeded fit")):
        out = ex._measure(torch.randn(6, 3), torch.full((6,), 1), torch.randn(8, 3), 3, work, calls)
    assert calls == [6] and work.boost.trees == 0 and work.boost.fits == 1
    assert out.shape == (8, 3) and (out.argmax(1) == 1).all()
    assert (out == out[:1]).all()
    torch.testing.assert_close(out[0, 1]-out[0, 0], torch.tensor(3001.).log())


def test_other_references_unchanged() -> None:
    calls = []
    args = (torch.randn(6, 3), torch.arange(6) % 2, torch.randn(8, 3), 3, ex.reader.Work())
    unique = object()
    with patch.object(ex, "ORIGINAL", return_value=unique) as model:
        assert ex._measure(*args, calls) is unique
        model.assert_called_once_with(*args)
    assert calls == [0]


def test_degenerate_request_work() -> None:
    draws = [dict(trial=t, work=dict(boost=dict(trees=4*320))) for t in ex.reg.SEEDS]
    info = {"meta": np.array(json.dumps(dict(draws=draws)))}
    calls = [0, 17, 0, 0, 0]*3
    assert ex._account(info, calls)[0]["actual_fits"] == 4
    calls[0] = 8
    with pytest.raises(ValueError, match="accounting"):
        ex._account(info, calls)


def test_expected_coverage(tmp_path: Path) -> None:
    src = Source("clf", "fixture", 9, 20, 3, 2)
    with pytest.raises(ValueError, match="exception log"):
        ex._groups(tmp_path, tmp_path, [src])
    (tmp_path / "0.log").write_text("\n".join(f"begin clf 9 {j}\n{ex.REASON}" for j in (0, 1)))
    done, failed, logs = ex._groups(tmp_path, tmp_path, [src])
    assert not done and failed == [src] and len(logs) == 2
    ex.location(tmp_path, src, 0).touch()
    with pytest.raises(ValueError, match="missing splits"):
        ex._groups(tmp_path, tmp_path, [src])
