"""Native representations from held-out evidence. Use on A800 with _rars_lab.py.

    bash scripts/run_rars_lab.sh native1 12 native --source cat extra joint sparse

Only the undersampled context A and the queries receive column or row embeddings.
No intervention in this script uses post-ICL scores unless prefixed with late.
"""

from __future__ import annotations

import argparse
from collections import Counter
from types import SimpleNamespace

import torch
from torch import Tensor

from _rars_lab import View
from _rars_probe import _center, _rms, _source, inputs
from tabicl._model._tiled_context import tiled_rows


# ---- Native encoders for shallow messages
CONFIG = SimpleNamespace(ROW_CONFIG=SimpleNamespace(use_amp=True))


def standardize(x: Tensor, k: int) -> Tensor:
    """Keep query rows independent and limit extrapolation on nearly-constant features."""
    scale = x[:k].std(0).clamp_min(1.e-5)
    return ((x - x[:k].mean(0)) / scale).clamp(-5., 5.)


def columns(z: Tensor, k: int) -> dict[str, Tensor]:
    """Task-native score feature variants. Discard one redundant column for binary tasks."""
    p = z.softmax(1)
    out = dict(prob=p, log=_center(z), root=p.sqrt())
    return {name: standardize(x[:, :1] if x.shape[1] == 2 else x, k) for name, x in out.items()}


def encode(model, cols: Tensor, labels: Tensor, extra: Tensor | None = None) -> Tensor:
    """Use original target-aware column grouping and exactly one original class tape."""
    return tiled_rows(model, cols[None], labels[None], CONFIG, "first", extra_groups=extra).float()


def _native(model, data: dict, v: View, z: Tensor, variant: str) -> dict[str, Tensor]:
    k, ids, out = v.k, data["ids"], {}
    x = torch.cat((data["x"][ids], data["query"]))
    y = v.y[ids]
    h = v.h.float()
    for name, cols in columns(z, k).items():
        if name == "root" and z.shape[1] <= 2:
            continue
        auxiliary = encode(model, cols, y)
        base = h - h[:, :k].mean(1, keepdim=True)
        extra = auxiliary - auxiliary[:, :k].mean(1, keepdim=True)
        relative = _rms(base[0, :k]) / _rms(extra[0, :k]).clamp_min(.001)
        for weight in (.25, .5, .75, 1.):
            if variant == "compact" and weight not in (.25, .5):
                continue
            out[f"{name}_w{int(weight*100)}"] = v.forward(weight * (auxiliary - h))
        for weight in (.35, .7):
            out[f"{name}_sum{int(weight*100)}"] = v.forward(weight * relative * extra)
        if variant != "compact":
            out[f"{name}_center"] = v.forward(.5 * (relative * extra - base))
        if variant == "append":
            groups = model.col_embedder.feature_grouping(cols[None])
            joined = encode(model, x, y, groups)
            out[f"{name}_append"] = v.forward(joined - h)
            out[f"{name}_concat"] = v.forward(encode(model, torch.cat((x, cols), -1), y) - h)
    return out


def _observation(source: str, bank: dict, i: int, v: View) -> Tensor:
    if source == "sparse":
        return bank["sparse"][i]["s"]
    z, _ = _source(bank, source, v.k)
    return z


# ---- Forward dispatcher
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Score every intervention after restoring the original class order."""
    bank = inputs(args, idx, data)
    out = Counter()
    for source in args.source:
        for i, v in enumerate(vs):
            z = _observation(source, bank, i, v)
            runs = {"": z}
            if z.shape[1] > 10:
                runs["digit_"] = v.project(z.softmax(1)).clamp_min(1.e-7).log()
            for prefix, scores in runs.items():
                variant = "compact" if prefix else "append" if args.mode == "append" else "separate"
                arms = _native(model, data, v, scores, variant)
                for name, pred in arms.items():
                    out[source + "/" + prefix + name] += pred[:, v.mapping]
    return out
