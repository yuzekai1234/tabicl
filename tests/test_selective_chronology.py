"""A800: python -m pytest tests/test_selective_chronology.py."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import _selective_chronology as data
import study_selective_chronology as experiment


# ---- Chronological integrity is separate from the inference paths
def test_boundaries_and_rows():
    t = np.array([4, 1, 2, 12, 3, 5, 6, 11, 10, 9, 0, 8, 7, 12, 11])
    train, test = data._split(t)
    assert train.tolist() == [10, 1, 2, 4, 0, 5, 6, 12, 11, 9]
    assert test.tolist() == [7, 14, 3, 13]
    assert set(range(len(t))) - set(train) - set(test) == {8}
    assert t[train[-1]] < t[8] < t[test[0]]
    train, test = data._split(np.arange(43825))
    assert (len(train), len(test), train[-1], test[0]) == (35059, 8765, 35058, 35060)
    with pytest.raises(ValueError):
        data._split(np.zeros(13))


def test_reader_and_immutable_registration():
    header = "@relation demo\n@attribute Timestamp date\n"
    header += "".join(f"@attribute {k} real\n" for k in data.FEATURES)
    header += "@attribute Class {True, False}\n@data\n"
    example = "'2012-01-01T00:00:00'," + "1.0," * 10
    content = (header + example + "True\n" + example + "False\n").encode()
    df = data._arff(content, "demo")
    assert df["Class"].tolist() == ["True", "False"]
    assert len(data.FEATURES) == 10 and "Timestamp" not in data.FEATURES
    assert len(data.FILES) == 27 and not {41763, 41718, 41865, 41843, 41833} & {x[0] for x in data.FILES.values()}
    with pytest.raises(ValueError):
        data._arff(content, "different")
    original = experiment.experiment.COLLECTIONS
    with experiment._collection(data):
        assert experiment.experiment.COLLECTIONS == (data.SUITE,)
        assert experiment.report.study._inventory == data.inventory
    assert original == experiment.experiment.COLLECTIONS
