"""Check CDC selection stability under support layouts and synthetic query caps.

    python scripts/diagnose_selective_layout.py --name a92_layout

The only inputs are training rows. Dummy query rows repeat the first training
row and are never supplied to retrieval, even for standardization.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re

import numpy as np
import pandas as pd
import torch
from torch import Tensor

import eval_clf as bench
from eval_selective import OFFICIAL, RESULTS
from tabicl import TabICLClassifier
from tabicl._model._active import cyclic_indices
from tabicl._model._metric import MetricMemory
from tabicl._model._neighborhood_cut import _neighbors
from tabicl._model._support_value import _contest, row_value


# ---- Layout and reduction diagnostic
NAME = "CDC_Diabetes_Health_Indicators"


def _digest(t: Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
def _probe() -> pd.DataFrame:
    xtr, ytr = bench._load_talent(NAME, "train")
    clf = TabICLClassifier(
        model_path=OFFICIAL, allow_auto_download=False, n_estimators=1, device="cuda:0",
        use_amp=True, use_fa3=False, random_state=42,
    ).fit(xtr, ytr)
    g = clf.ensemble_generator_
    results, base = [], {}
    n, c = len(ytr), clf.n_classes_
    seed = bench._seed(NAME, 0, 17)
    for cap in (0, 1, 2048, 40589):
        dummy = clf.X_encoder_.transform(xtr.iloc[np.zeros(cap, dtype=int)]) if cap else None
        (xs, ys), = g.transform(X=dummy, mode="both" if cap else "train").values()
        x = torch.as_tensor(xs[0], dtype=torch.float32, device=clf.device_)[:n]
        y = torch.as_tensor(ys[0], dtype=torch.long, device=clf.device_)
        picked = cyclic_indices(y, math.ceil(n / 2), seed, 0)
        for mode, z in (("native", x), ("columns", x.T.contiguous().T), ("rows", x.contiguous())):
            bank = MetricMemory.fit(z, y, c, 42, 0)
            gen = torch.Generator(device=y.device).manual_seed(seed)
            probes = torch.randperm(n, generator=gen, device=y.device)[:8192]
            near = _neighbors(bank.bank, probes)
            score = row_value(bank.bank, y, c, "value", seed)
            chosen = _contest(y, picked, score, seed + 17)
            if not cap:
                base[mode] = bank, near, chosen
            first, reference, selected = base[mode]
            overlap = torch.isin(chosen, selected).sum()
            results.append(dict(
                layout=mode, cap=cap, stride0=z.stride(0), stride1=z.stride(1),
                features=_digest(z), labels=_digest(y), index=_digest(bank.bank),
                near=_digest(near), value=_digest(score), indices=_digest(chosen),
                changed=int(len(chosen) - overlap), changed_neighbors=int((near != reference).sum()),
                max_z=float((first.bank - bank.bank).abs().max()),
            ))
    return pd.DataFrame(results)


def main() -> None:
    """Fail if a fixed memory layout still depends on dummy query count."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    args = p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.name):
        p.error("Invalid output name")
    dst = RESULTS / args.name
    dst.mkdir(exist_ok=False)
    data = _probe()
    data.to_csv(dst / "pairs.csv", index=False, mode="x")
    print(data[["layout", "cap", "stride0", "stride1", "changed", "changed_neighbors", "max_z"]])
    if (data.features.nunique() != 1 or data.labels.nunique() != 1
            or data[data.layout == "rows"].indices.nunique() != 1):
        raise ValueError("Canonical selection not invariant to query shape")


if __name__ == "__main__":
    main()
