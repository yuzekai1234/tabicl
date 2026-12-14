"""A800: python -m pytest tests/test_selective_interventions_queue.py."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from queue_selective_interventions import STAGES, _worker_args


@pytest.mark.parametrize("stage", STAGES)
def test_preserve_declarations(stage):
    cmd = _worker_args(stage, ["tabarena", "talent"])
    assert cmd[cmd.index("--suites") + 1:][:2] == ["tabarena", "talent"]
    if stage == "cost":
        assert cmd[0].endswith("profile_selective_transfer.py")
        return
    assert cmd[cmd.index("--reader") + 1] == "paired"
    assert ("--original_delta" in cmd) == (stage == "trace")
    assert ("--memory" in cmd) == (stage == "local")
    selection = cmd[cmd.index("--sample_seeds") + 1:]
    assert selection[:3] == ["17", "71", "209"]
    if stage == "trace":
        assert selection[3:5] == ["312", "873"]
        assert cmd[cmd.index("--profiles") + 1:][:3] == ["1/4", "1/2", "1/8"]
    else:
        assert cmd[cmd.index("--profiles") + 1:][:2] == ["1/4", "--sample_seeds"]
    if stage == "full":
        assert cmd[0].endswith("study_selective_dense_reader.py")
    else:
        role = "native" if stage in ("trace", "local") else stage
        assert cmd[cmd.index("--role") + 1] == role
