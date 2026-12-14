"""Shrink the class likelihood to families with a measured conditional effect.

    bash scripts/run_rars_lab.sh trim1 4 trim --panel half1 --evidence hbank1 \
        --source GNCELBR GNCELB GNCRF GNRB --args CE tree1.last

The conditional field uses a single shared optimization. For each law, its
scalar posterior is available in full to the direct and indirect paths.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_joint_fit import group, observation, score, solve
from _rars_lab import RUNS, View
from _rars_probe import inputs


# ---- Separate one likelihood into its summands
def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """No nested calibration. Every raw tree channel for A is a function of U alone."""
    bank = inputs(args, idx, data)
    pattern = "".join(sorted(set("".join(args.source))))
    blocks, count, order, y, ids = group(data, pattern)
    components = dict(zip(pattern, blocks))
    out, save = {}, {}
    for src in args.args:
        if src == "none":
            tree = blocks[0].new_zeros((len(blocks[0]), len(count), 1))
        elif src in ("C", "E", "CE") or src.endswith(".last"):
            tree = observation(data, bank, vs[0], src, args, idx)
        else:
            raise ValueError(src)
        for labels in args.source:
            channels = [components[s] for s in labels]
            z, parts = solve(channels, y[ids], count, order, tree, .5, 4., 0.)
            if src == "none":
                parts = parts[:, :, :-1]
            key = labels+"_"+src.split(".")[-1]
            save[key] = z
            for tag, val in score(vs, y, ids, z, parts, order, raw).items():
                if not tag.endswith("/mean"):
                    out[key+"/"+tag] = val
    torch.save(dict(**save, key=data["meta"]["key"], assigned=data["meta"]["assigned"]),
               RUNS / args.name / f"{idx}.pt")
    return out
