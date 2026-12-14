"""A800 checks of nested training access, row-wise isolation and factorial billing."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from _rars_reg_data import Table
from _rars_value_access import fold_indices, scopes
from report_rars_reg_union_access import cell
from report_rars_union_access import name
from study_rars_reg_access import ACCESS, limit_table, read_access
from study_rars_reg_union_access import ARMS as REAL, bill
from study_rars_union_access import ARMS as DISCRETE
from study_rars_union_banks import restricted_read
from study_rars_value import receiver_order


# ---- Fixed recipient indices, label isolation before global training statistics
def test_fixed_population_and_source_exclusion() -> None:
    n, seed = 131, 89
    ids = torch.arange(0, n, 4)
    order = receiver_order(ids, seed)
    prev, recipients = ids, []
    for tag, allowed in scopes(ids, n, seed).items():
        pct = int(tag[1:])
        assert len(allowed) == (pct*n + 99)//100
        assert torch.equal(allowed[torch.searchsorted(allowed, prev)], prev)
        active = torch.searchsorted(allowed, ids)
        folds = []
        for fit, cal, recv, extra in fold_indices(active, order, len(allowed)):
            train = set(allowed[fit].tolist())
            assert train.isdisjoint(set(ids[recv].tolist()) | set(ids[cal].tolist()))
            assert set(allowed[extra].tolist()) <= train
            folds.append((tuple(ids[recv].tolist()), tuple(ids[cal].tolist())))
        recipients.append(folds)
        prev = allowed
    assert recipients[0] == recipients[1] == recipients[2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 only")
def test_class_held_labels_cannot_reach_own_measurements() -> None:
    n, seed = 127, 83
    gen = torch.Generator(device="cuda").manual_seed(173)
    x = torch.randn(n, 9, generator=gen, device="cuda")
    y = torch.arange(n, device="cuda") % 3
    ids = torch.arange(0, n, 4, device="cuda")
    query = torch.randn(5, 9, generator=gen, device="cuda")
    order = receiver_order(ids, seed)
    recv = order.tensor_split(2)[1]
    altered = y.clone()
    altered[ids[recv]] = (y[ids[recv]] + 1) % 3
    for rows in scopes(ids, n, seed).values():
        active = torch.searchsorted(rows, ids)
        a, b = (restricted_read(x[rows], v[rows], query, active, order, 3, seed) for v in (y, altered))
        for key in ("z", "m"):
            assert torch.equal(a[key][recv.cpu()], b[key][recv.cpu()])
        assert a["direct"] != b["direct"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="A800 only")
def test_continuous_held_labels_cannot_reach_own_measurements() -> None:
    n, seed = 127, 77
    rng = np.random.default_rng(814)
    x, q = pd.DataFrame(rng.normal(size=(n, 6))), pd.DataFrame(rng.normal(size=(7, 6)))
    x.columns = q.columns = list("abcdef")
    y = rng.normal(size=n)
    ids = np.arange(0, n, 4)
    order = np.random.default_rng(seed+143).permutation(len(ids))
    recv = np.array_split(order, 2)[0]
    altered = y.copy()
    altered[ids[recv]] += .4
    prev = ids
    for pct in ACCESS:
        arr = []
        for v in (y, altered):
            table, active, rows = limit_table(Table(x, v, q), ids, seed, pct)
            assert np.array_equal(rows[active], ids)
            assert np.array_equal(rows[np.searchsorted(rows, prev)], prev)
            arr.append(read_access(table, active, seed))
        prev = rows
        assert torch.equal(arr[0].scores[recv], arr[1].scores[recv])
        assert not np.array_equal(arr[0].refit, arr[1].refit)


# ---- Matched controls may require an extra donor, deployment never does
def test_all_crosses_and_charges() -> None:
    base = dict(col=3, row=2, icl=7, decoder=5)
    doses = {}
    for p in ACCESS:
        reader = dict(omitted=dict(matmul=p), calibration=dict(matmul=1), refit=dict(matmul=3))
        doses[str(p)] = dict(reader=reader, write=dict(matmul=8))
    notes = dict(doses=doses)
    for o in ACCESS:
        proposed = bill(base, notes, f"p{o}_proposed")
        assert proposed == dict(**base, reader=o+4, write=8)
        assert bill(base, notes, f"p{o}_late") == dict(**base, reader=o+4)
        assert bill(base, notes, f"p{o}_matched") == dict(**proposed, extra_icl=12)
        assert bill(base, notes, f"p{o}_write") == dict(**base, reader=o+1, write=8)
        for w in ACCESS:
            arm = cell(w, o)
            assert arm in REAL and name(f"p{w}", f"p{o}") in DISCRETE
            out = bill(base, notes, arm)
            assert out["reader"] == o + 4 + (w + 1 if w != o else 0)
            assert out["write"] == 8 and out["extra_icl"] == 12
