"""A800, conda tabicl: python -m pytest tests/test_selective_transfer_audit.py."""

from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_selective_transfer as audit


# ---- One split with a full+reader comparison and a deliberately tiny numerical discrepancy
def _grid() -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = dict(auc=.82, acc=.76, logloss=.38, brier=.18, ece=.06)
    inputs = dict(suite="longdev", dataset="example", split="0", row_key="train_test", sample_seed=17,
                  n=20000, d=10, q=5000, classes=3, family="example", strict_source=False, tail_count=0)
    timed = dict(**inputs, seed=42, precision="amp", **scores, actual_views=1, contexts=1, probes=0)
    data = [dict(**timed, point=audit.BASE, k=0, support_slots=20000)]
    trace = []
    for point, (arm, profile) in audit.ARMS.items():
        selected = inputs["n"] // int(profile.split("/")[1])
        k = inputs["n"] if arm == "fullblend" else selected
        signature = str(selected).rjust(64, "0")
        data.append(dict(**timed, point=point, selection_sha=signature, k=k % inputs["n"], support_slots=k))
        trace.append(dict(**inputs, **scores, **{"ref_" + m: x for m, x in scores.items()},
                          point=arm, reference="dense", profile=profile, k=k, selected=selected,
                          active_sha=signature, query_updates=60000, updates=12 * k, summaries=0))
    trace[0]["auc"] += .0001
    return pd.DataFrame(data), pd.DataFrame(trace)


def test_full_readout_counts_n_but_hashes_k():
    wall, trace = _grid()
    df = audit._reconcile(wall, trace)
    assert len(df) == len(audit.ARMS)
    assert df.gap_auc.max() == pytest.approx(.01)
    control = df[df.arm == "fullblend"].iloc[0]
    assert control.selected == 5000 and control.updates == 240000 and control.k == 0


@pytest.mark.parametrize("key,value", [
    ("active_sha", "ff"), ("row_key", "other_split"), ("updates", 240000), ("summaries", 1),
    ("query_updates", 60001), ("d", 20),
])
def test_mismatch_rejected(key, value):
    wall, trace = _grid()
    trace.loc[0, key] = value
    with pytest.raises(ValueError, match="Mismatched"):
        audit._reconcile(wall, trace)


def test_missing_or_repeated_policy_rejected():
    wall, trace = _grid()
    for damaged in (wall.iloc[1:], pd.concat((wall, wall.iloc[:1]))):
        with pytest.raises(ValueError, match="operating point"):
            audit._reconcile(damaged, trace)


def test_identical_readout_for_paired_write():
    wall, trace = _grid()
    wall["point"] = wall.point.str.replace("sample_codesfold", "sample_codespaired", regex=False)
    with pytest.raises(ValueError, match="operating point"):
        audit._reconcile(wall, trace)
    result = audit._reconcile(wall, trace, "paired")
    assert result.query_updates.eq(60000).all()
    assert result.loc[result.arm == "fullblend", "point"].item() == "t1_codesfold_first/1/0"
