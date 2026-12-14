"""Factor the signed attention response into all four dyads of a support-side prediction and its residual.

    bash scripts/run_rars_functional.sh qbil bilinear first
    bash scripts/run_rars_unified.sh rbil01 4 4 1 study_rars_reg_functional.py --mode bilinear --tag rbil01

Counterfactuals only, not an inference algorithm. All sixteen arms share
the widened attention shape and preserve the original value coordinates.
"""

from __future__ import annotations

from math import comb

import torch
from torch import Tensor

from _rars_similarity import Model, Pair, widened


# ---- F=A B', X=A v', Y=u B', R=u v', with a=A+u and b=B+v
PLAYERS = ("F", "X", "Y", "R")
MASKS = tuple(f"mask{n:02d}" for n in range(16))
ARMS = ("off", "old", "neg", "zero", "added", "padded", *MASKS)


def factors(a: Tensor, b: Tensor, fit: Pair, mask: int) -> Pair:
    """Produce one factorization without materializing the query-by-support product."""
    if not 0 <= mask < 16:
        raise ValueError(mask)
    p, r = fit
    u = a - p
    v = b - r
    # The basis on the key side is fixed for every intervention.
    def select(left: int, right: int) -> Tensor:
        if mask & left:
            return a if mask & right else p
        return u if mask & right else torch.zeros_like(a)
    return torch.cat((select(1, 4), select(2, 8)), -1), torch.cat((r, v), -1)


def probe(name: str, bank: dict[str, Pair], values: Tensor, model: Model) -> Tensor:
    """Add designated signed terms to the common untreated donor scores."""
    q, k = bank["off"]
    if "diff" not in bank:
        a, b = (.5*(up.float() - dn.float()) for up, dn in zip(bank["old"], bank["neg"], strict=True))
        bank["diff"] = a, b
        bank["reconstructed"] = model.project(a), model.project(b)
    a, b = bank["diff"]
    if name in ("zero", "added"):
        extra = (a if name == "added" else torch.zeros_like(a)), b
    elif name == "padded":
        extra = torch.cat((a, torch.zeros_like(a)), -1), torch.cat((b, torch.zeros_like(b)), -1)
    else:
        extra = factors(a, b, bank["reconstructed"], MASKS.index(name))
    return widened(q, k, values, *extra)


# ---- Score all orders rather than choosing one path to the endpoint
def contributions(x: dict[str, float]) -> dict[str, float]:
    """Decompose a utility with larger values preferred, separately for every draw."""
    d = [x[name]-x[MASKS[0]] for name in MASKS]
    output = {"wide_zero_drift": x[MASKS[0]]-x["zero"], "added_net": x["added"]-x["zero"],
              "wide_net": d[15], "padded_net": x["padded"]-x[MASKS[0]],
              "width_drift": (x["padded"]-x[MASKS[0]]) - (x["added"]-x["zero"]),
              "split_drift": x[MASKS[15]] - x["padded"],
              "uncrossed": d[9], "mixed_only": d[6],
              "FR_interaction": d[9]-d[1]-d[8],
              "mixed_after_FR": d[15]-d[9], "FR_after_mixed": d[15]-d[6],
              "joint_interaction": d[15]-d[6]-d[9],
              "both_minus_F": d[15]-d[1], "both_minus_R": d[15]-d[8]}
    for i, name in enumerate(PLAYERS):
        bit = 1 << i
        output["alone_"+name] = d[bit]
        output["last_"+name] = d[15]-d[15-bit]
        output["share_"+name] = sum((d[j+bit]-d[j])/(4*comb(3, j.bit_count()))
                                    for j in range(16) if not (j & bit))
    if abs(sum(output["share_"+t] for t in PLAYERS)-d[15]) > 1.e-9*(1.+abs(d[15])):
        raise ValueError("Attribution fails to span the complete intervention")
    return output
