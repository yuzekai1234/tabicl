"""Recompute the paired shallow scores after a change of conditional kernel.

    bash scripts/run_rars_lab.sh lbank1 8 rebank --panel lap1 --evidence hbank1 --source GNCELB --args CEA CE

Reuse only the preexisting full N query reference, never a held-anchor prediction.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

import _rars_joint as joint
from _rars_gain import compare
from _rars_lab import RUNS, View
from _rars_map import support
from _rars_quota import prior
from _rars_reduce import heads, score


# ---- Reuse the common full shallow projection, reconstruct both receiving folds
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Rebuild the read after confirming full train, query, and class consistency."""
    ref = torch.load(RUNS / args.evidence / f"{idx}.pt", weights_only=True, map_location="cuda")
    x, y, target, c, _, _, _, labels, ids = support(data)
    if data["meta"]["key"] != ref["key"] or tuple(ref["full"].shape[:2]) != (len(target)-len(ids), c):
        raise ValueError("Inconsistent training population")
    obs, _ = joint.bank(x, y, target[:len(ids)], c)
    bank = {"u": torch.as_tensor(obs, device=x.device, dtype=torch.float32), "full": ref["full"]}
    peers = heads(bank, data, args.args)
    torch.save(dict(**bank, **peers, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    out = {}
    change = sum(prior(v.y, ids, v.c)[v.mapping] for v in vs)
    for source in args.source:
        z = data[source]
        for name, t in peers.items():
            values = score(vs, data, raw, z, t)
            deep = {key: values["only/"+key]-change for key in ("mean", "pair")}
            for path, val in compare(data, z, t, change, raw, deep).items():
                out[f"{source}/{name}/{path}"] = val
    return out
