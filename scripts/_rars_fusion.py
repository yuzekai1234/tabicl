"""Hold all evidence constant while separating its hidden and direct channels.

    bash scripts/run_rars_lab.sh late1 8 channel --source hist1.GNCELB

Each family has a strict late-only twin. Compare different output information sets
explicitly. The alternate outputs are controls, never a per-table model menu.
"""

from __future__ import annotations

import argparse

import torch
from torch import Tensor

from _rars_lab import View
from _rars_paired import receive
from _rars_probe import inputs
from _rars_spread import old
from _rars_transfer import evidence


# ---- Interventions at one fixed input alpha
def coefficients(sources: dict, output: dict, names: list[str], coded: bool) -> dict:
    """Compare shared, equal direct weights and original v2 weighting."""
    out = dict()
    for name, raw in output.items():
        out["only/" + name] = raw
    for pattern in names:
        z = sum(sources[s] for s in pattern) / len(pattern)
        out[f"{pattern}/alone"] = z
        for i in (3, 5, 7):
            w = i / 10.
            for name, raw in output.items():
                out[f"{pattern}/{i}/{name}"] = raw.lerp(z, w)
        beta = .75 if coded else .5
        for name, raw in output.items():
            out[f"{pattern}/v/{name}"] = raw.lerp(z, beta)
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Direct readout of the writing source stays in the strong late control."""
    bank = inputs(args, idx, data)
    k = len(data["ids"])
    reference = old(vs, data, bank, raw)
    z, y = evidence(args.source[0], args, idx, data, bank, 0, vs[0])
    fields = {"S": [s["s"] for s in bank["sparse"]], "J": bank["joint"], "G": z}
    readers = {"off": raw, **receive(vs, fields, y)}
    shallow = {"S": reference["sparse"], "J": bank["joint"][k:], "G": z[k:],
               "T": bank["full"][:, :, 0], "E": bank["full"][:, :, 1],
               "C": bank["u"][k:, :, 0], "F": bank["u"][k:, :, 1]}
    names = args.args or "G T E J GT GE GC GF TE GS GJ SJ SGJ".split()
    out = coefficients(shallow, readers, names, len(vs) > 1)
    out.update({key: reference[key] for key in ("v2", "v2late")})
    return out
