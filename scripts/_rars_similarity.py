"""Representational and intervention tests of support-identified similarity in frozen attention.

Use via study_rars_functional.py or study_rars_reg_functional.py on A800 only.
The responses on three trajectories are counterfactual diagnostics, never a
prediction recipe. Support-side solves have no access to evaluation labels.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt
from unittest.mock import patch

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tabicl._model import attention

Pair = tuple[Tensor, Tensor]
DIAGNOSTIC = (
    "off", "old", "neg", "zero", "added", "early", "middle", "late", "read_q", "read_k", "read_both",
    "unread", "gram_zero", "gram", "gram_late", "gram_early", "gram_reverse",
)
BOOST = (
    "off", "old", "plain_zero", "plain_more", "plain_less", "plain_end", "plain_front",
    "joint_zero", "joint_more", "joint_less", "joint_end", "joint_front", "plain_project", "joint_project",
    "plain_pad", "joint_pad",
)
SOURCE = ("raw", "delta", "evidence")
TRAJECTORY = ("native", "on", "change", "product", "mid_change")
COSINES = tuple(f"{u}_{path}_{src}" for u in ("row", "both") for path in TRAJECTORY for src in SOURCE)
STATS = COSINES + tuple("rms_"+x for x in TRAJECTORY) + ("slope_product", "slope_native", "slope_on")


# ---- Regression of native projections on a fixed centered evidence coordinate
@dataclass(frozen=True)
class Model:
    """Support-only design and denominator. Q always includes the K support rows first."""

    z: Tensor
    op: Tensor
    square: Tensor
    k: int

    @classmethod
    def fit(cls, scores: Tensor, k: int) -> Model:
        """One small Gram system for all heads and layers."""
        z = scores.float() - scores[:k].float().mean(0)
        g = z[:k].T @ z[:k]
        square = g.square().sum().clamp_min(1.e-18)
        g.diagonal().add_(.01*g.trace().clamp_min(1.e-8))
        op = torch.linalg.solve_ex(g, z[:k].T).result
        return cls(z, op, square, k)

    def project(self, state: Tensor) -> Tensor:
        """Pooled coefficient, indexed by head. No query participates in the solve."""
        coeff = self.op @ state[:, :, :self.k].float()
        return self.z[:state.size(2)] @ coeff

    def slope(self, q: Tensor, key: Tensor) -> Tensor:
        """Coefficient of the logit numerator in the span of Z Z^T."""
        matrix = self.z[:self.k].T
        a, b = matrix @ q[:, :, :self.k].float(), matrix @ key.float()
        return (a*b).sum((-2, -1), keepdim=True)/self.square


def widened(q: Tensor, k: Tensor, v: Tensor, q2: Tensor, k2: Tensor) -> Tensor:
    """Exact denominator and values, with one additional inner product per head."""
    d = q.size(-1)
    a = torch.cat((q, q2.to(q)), -1)
    b = torch.cat((k, k2.to(k)), -1)
    return F.scaled_dot_product_attention(a, b, F.pad(v, (0, q2.size(-1))), scale=1./sqrt(d))[..., :d]


def scalar(
    q: Tensor, k: Tensor, v: Tensor, z: Tensor, slope: Tensor, *, flexible: bool = False,
) -> Tensor:
    """Apply a scalar kernel inside softmax. Tile the few very wide cases instead of truncating."""
    d = q.size(-1)
    n = k.size(2)
    extra = max(d, ((z.size(1)+7)//8)*8) if flexible else d
    if z.size(1) <= extra and d + extra <= 256:
        f = F.pad(z, (0, extra-z.size(1)))
        root = slope.abs().sqrt()
        return widened(q, k, v, f*root, f[:n]*(root*slope.sign()))
    # No approximations on 100-class datasets. Compare to a matching mask control.
    tile = max(8, (2**(25 if flexible else 22))//(n*q.size(1)))
    result = []
    for start in range(0, len(z), tile):
        rows = slice(start, start+tile)
        mask = (slope * (z[rows] @ z[:n].T) / sqrt(d)).to(q)
        result.append(F.scaled_dot_product_attention(q[:, :, rows], k, v, attn_mask=mask))
    return torch.cat(result, dim=2)


# ---- Post-hoc measurements over a fixed submatrix. Independent of any intervention
def _center(z: Tensor, both: bool) -> Tensor:
    centered = z - z.mean(-1, keepdim=True)
    return centered - centered.mean(-2, keepdim=True) if both else centered


def similarity(
    design: Model, pairs: dict[str, Pair], gram: dict[str, Tensor], sample: Pair,
) -> Tensor:
    """Compute signed alignment per head. No outcomes and no quadratic full-table allocation."""
    ids, ref = sample
    q0, k0 = pairs["off"]
    qp, kp = pairs["old"]
    qn, kn = pairs["neg"]
    qd, kd = .5*(qp.float()-qn.float()), .5*(kp.float()-kn.float())
    scale = 1./sqrt(q0.size(-1))

    def read(q: Tensor, k: Tensor) -> Tensor:
        return (q[0, :, ids].float() @ k[0, :, ref].float().transpose(-1, -2)) * scale

    a, b, j = read(q0, k0), read(qp, kp), read(qd, kd)
    m = read(.5*(qp.float()+qn.float()), .5*(kp.float()+kn.float()))
    matrices = torch.stack((a, b, b-a, j, m-a))
    evidence = torch.stack([gram[key] for key in SOURCE])
    results = []
    for both in (False, True):
        x = F.normalize(_center(matrices, both).flatten(-2), dim=-1)
        y = F.normalize(_center(evidence, both).flatten(-2), dim=-1)
        results.append((x @ y.T).transpose(0, 1).flatten(1))
    rms = _center(matrices, False).square().mean((-1, -2)).sqrt().T
    slopes = [design.slope(q, k).flatten()[:, None] for q, k in ((qd, kd), (q0, k0), (qp, kp))]
    record = torch.cat([*results, rms, *slopes], dim=1)
    if record.size(1) != len(STATS):
        raise ValueError("Incomplete record")
    return record


def _probe(
    arm: str, j: int, bank: dict[str, Pair], v: Tensor, model: Model,
) -> Tensor:
    q, k = bank["off"]
    if "diff" not in bank:
        up, down = bank["old"], bank["neg"]
        dq, dk = (.5 * (a.float()-b.float()) for a, b in zip(up, down, strict=True))
        bank["diff"] = (dq, dk)
        bank["pred"] = model.project(dq), model.project(dk)
        bank["slope"] = model.slope(dq, dk), model.square
    a, b = bank["diff"]
    r, s = bank["pred"]
    if arm.startswith("gram"):
        amount = {"gram": 1., "gram_zero": 0., "gram_late": float(j >= 8),
                  "gram_early": float(j < 4), "gram_reverse": -1.}[arm]
        return scalar(q, k, v, model.z, amount*bank["slope"][0])
    if arm in ("zero", "early", "middle", "late"):
        start = {"zero": -4, "early": 0, "middle": 4, "late": 8}[arm]
        if j not in range(start, start+4):
            a = torch.zeros_like(a)
    elif arm in ("read_q", "read_k", "read_both"):
        if arm != "read_k":
            a = r
        if arm != "read_q":
            b = s
    elif arm == "unread":
        a, b = a-r, b-s
    elif arm != "added":
        raise ValueError(arm)
    return widened(q, k, v, a, b)


def _boost(arm: str, j: int, q: Tensor, k: Tensor, v: Tensor, model: Model) -> Tensor:
    if arm in ("project", "pad"):
        a, b = model.project(q), model.project(k)
        return widened(q, k, v, a*(.5 if arm == "project" else 0.), b*.5)
    rate = {"zero": 0., "more": .25, "less": -.25, "end": .25*int(j >= 8), "front": .25*int(j < 4)}[arm]
    return scalar(q, k, v, model.z, rate*model.slope(q, k), flexible=True)


# ---- The donor branch for the causal probe and the live, single-pass candidate never mix
@torch.no_grad()
def run(
    pred: nn.Module, off: Tensor, on: Tensor, negative: Tensor, field: Tensor, hidden: Tensor,
    k: int, finish: Callable[[Tensor], Tensor], mode: str, order: Tensor | None = None,
) -> tuple[dict[str, Tensor], Tensor | None]:
    """Compute the paired arms; width- and mask-matched controls are explicit arms."""
    if mode == "readable":
        from _rars_pre_kernel import READABLE, designs, intervene
        from _rars_unified import EvidenceField

        if order is None or len(order) != k:
            raise ValueError("Require fold membership for the residual readout")
        names = READABLE
    elif mode == "bilinear":
        from _rars_bilinear_path import ARMS, probe
        from _rars_pre_kernel import compact

        names = ARMS
    else:
        names = {"similarity": DIAGNOSTIC, "boost": BOOST}[mode]
    enc = pred.tf_icl
    if not (len(enc.blocks) == 12 and off.shape == on.shape == negative.shape and len(off) == 1):
        raise ValueError("Expected a single matched frozen context")
    states = {a: on if a.startswith("joint_") or a == "old" else negative if a == "neg" else off for a in names}
    with torch.autocast(off.device.type, enabled=False):
        if mode == "readable":
            models, receipt = designs(hidden, EvidenceField(field, order), on[0].float()-off[0].float())
        elif mode == "bilinear":
            model, _ = compact(on[0].float()-off[0].float(), k, min(32, field.size(1)))
        else:
            model = Model.fit(field, k)
        generator = torch.Generator(device=off.device).manual_seed(1889)
        iq = k + torch.randperm(len(hidden)-k, device=off.device, generator=generator)[:128]
        ik = torch.randperm(k, device=off.device, generator=generator)[:256]
        x = {"raw": hidden.float(), "delta": on[0].float()-off[0].float(), "evidence": field.float()}
        grams = {label: z[iq] @ z[ik].T for label, z in x.items()}
    trace = []
    with attention.flash_attn3_toggle(False):
        for j, block in enumerate(enc.blocks):
            native = attention.bounded_sdpa
            bank = {}
            for arm, state in states.items():
                calls = []

                def change(q: Tensor, key: Tensor, v: Tensor, mask: Tensor | None, dropout: float) -> Tensor:
                    if mask is not None or dropout != 0. or key.size(-2) != k or q.size(-1) != v.size(-1):
                        raise ValueError("Unexpected attention call")
                    calls.append(True)
                    if arm in ("off", "old", "neg"):
                        bank[arm] = q, key
                        return native(q, key, v, None, 0.)
                    with torch.autocast(q.device.type, enabled=False):
                        if mode == "readable":
                            return intervene(arm, bank, v, models)
                        if mode == "bilinear":
                            return probe(arm, bank, v, model)
                        if mode == "similarity":
                            return _probe(arm, j, bank, v, model)
                        return _boost(arm.split("_")[1], j, q, key, v, model)

                with patch.object(attention, "bounded_sdpa", change):
                    norm = block.norm1(state)
                    keys = norm[:, :k]
                    y = state + block._attn_block(norm, keys, keys, rope=enc.rope)
                if len(calls) != 1 or not block.norm_first:
                    raise ValueError("Mismatched pre-norm attention")
                states[arm] = y + block._ff_block(block.norm2(y))
            if mode == "similarity":
                with torch.autocast(off.device.type, enabled=False):
                    trace.append(similarity(model, bank, grams, (iq, ik)))
            del bank
        out = {a: finish(pred.decoder(pred.ln(h))) for a, h in states.items()}
    if mode == "readable":
        return out, receipt
    return out, torch.stack(trace) if trace else None
