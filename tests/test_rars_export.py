"""Test source export on A800. No dataset or model is opened.

    python -m pytest -q tests/test_rars_export.py
"""

import ast
import hashlib
import json
import os
from pathlib import Path
from subprocess import run
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from export_rars_inference import TAKE, _key, _subset, export


# ---- Deterministic, recorded inputs and no datasets, fixtures or weights
def test_runtime_artifact(tmp_path: Path) -> None:
    first = export(tmp_path / "first")
    second = export(tmp_path / "second")
    assert first.read_bytes() == second.read_bytes()
    receipt = json.loads((first.parent / "manifest.json").read_text())
    assert receipt["sha256"] == hashlib.sha256(first.read_bytes()).hexdigest()
    with pytest.raises(FileExistsError):
        export(tmp_path / "first")
    with zipfile.ZipFile(first) as bundle:
        assert len(bundle.namelist()) == len(receipt["inputs"])+1 == receipt["entries"]
        assert all(n.startswith("rars_frozen/") and n.endswith(".py") for n in bundle.namelist())
        for src, record in receipt["inputs"].items():
            stored = bundle.read("rars_frozen/"+record["filename"])
            assert hashlib.sha256(stored).hexdigest() == record["output_sha256"]
            plain = (ROOT / "scripts" / src).read_text(encoding="utf-8")
            assert hashlib.sha256(plain.encode()).hexdigest() == record["source_lf_sha256"]
            if src[:-3] in TAKE:
                reference = {_key(n): ast.dump(n) for n in ast.parse(plain).body if _key(n)}
                candidate = {_key(n): ast.dump(n) for n in ast.parse(stored).body if _key(n)}
                assert candidate == {k: reference[k] for k in TAKE[src[:-3]].split()}


def test_runtime_import(tmp_path: Path) -> None:
    archive = export(tmp_path / "pack")
    # The interpreter starts outside the checkout, with neither scripts nor
    # the checkout root on sys.path. This also checks imports under zipimport.
    paths = [archive, ROOT / "src", ROOT.parent / "vendor"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)))
    probe = """
import inspect, sys
import rars_frozen as api
assert '.zip/' in api.__file__
assert set(api.__all__) == {'classify', 'regress', 'Prediction', 'Frozen'}
assert list(inspect.signature(api.classify).parameters) == ['x', 'y', 'query', 'seed', 'arm']
assert list(inspect.signature(api.regress).parameters) == ['x', 'y', 'query', 'seed', 'n_estimators', 'engine']
assert not any(name.startswith(('_rars_', 'study_rars', 'predict_rars', 'report_rars')) for name in sys.modules)
import pandas as pd
import numpy as np
x = pd.DataFrame({'a': [1, 2, 3, 4]})
try:
    api.classify(x, np.arange(4), x)
except ValueError:
    pass
else:
    raise AssertionError("uncovered class cover")
try:
    api.regress(x, np.arange(4), x, n_estimators=0)
except ValueError:
    pass
else:
    raise AssertionError("invalid ensemble size")
"""
    run([sys.executable, "-c", probe], cwd=tmp_path, env=env, check=True, timeout=150)


def test_runtime_missing_declaration() -> None:
    with pytest.raises(ValueError):
        _subset("def f(): pass", "_probe", "g")
    with pytest.raises(ValueError):
        _subset("def f(): pass\ndef f(): pass", "_probe", "f")
