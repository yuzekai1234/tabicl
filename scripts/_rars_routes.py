"""Separate residual evidence routes in a frozen pre-norm TabICLv2 predictor.

Use via study_rars_routes.py or study_rars_reg_routes.py on training panels.
All extra passes and FP32 attention reconstructions are diagnostic only.
"""

from __future__ import annotations

from collections.abc import Callable
from math import sqrt
from unittest.mock import patch

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from tabicl._model import attention


DIRECT = ("off", "a", "v", "av", "r", "ar", "vr", "on")
SPLIT = ("q", "k", "noq", "nok")
CLAMPS = ("take_a", "block_a", "take_v", "block_v")
ARMS = DIRECT + SPLIT + CLAMPS
MEASURES = ("tv", "entropy", "cosine", "self", "norm_a", "norm_v", "norm_cross", "norm_total",
            "target", "initial")
Projections = tuple[Tensor, Tensor, Tensor]


# ---- Observe the actual SDPA inputs, including all learned query scaling
def sample(k: int, n: int, device: torch.device) -> Tensor:
    """Sample fixed positions without replacement, independent of labels and features."""
    def portion(length: int, count: int) -> Tensor:
        count = min(length, count)
        return ((2 * torch.arange(count, device=device) + 1) * length) // (2 * count)
    return torch.cat((portion(k, 32), k + portion(n - k, 64)))


def _project(
    block: nn.Module,
    x: Tensor,
    k: int,
    rope: nn.Module | None,
    transform: Callable | None = None,
    capture_only: bool = False,
) -> tuple[Tensor, Projections]:
    capture = []
    native = attention.bounded_sdpa

    def redirect(q: Tensor, key: Tensor, v: Tensor, mask: Tensor | None, drop: float) -> Tensor:
        if mask is not None or drop != 0. or q.shape[0] != 1 or key.shape[2] != k or q.shape[2] != x.shape[1]:
            raise ValueError("Expected unmasked evaluation of exactly one context")
        capture.append((q, key, v))
        if capture_only:
            return torch.zeros_like(q)
        args = (q, key, v) if transform is None else transform(q, key, v)
        return native(*args, mask, drop)

    with patch.object(attention, "bounded_sdpa", redirect):
        if capture_only:
            # Match the packed native KV operation, including any low precision rounding.
            norm = block.norm1(x)
            kv = norm[:, :k]
            block._attn_block(norm, kv, kv, rope=rope)
            out = x
        else:
            out = block(q=x, train_size=k, rope=rope)
    if len(capture) != 1:
        raise RuntimeError("Expected exactly one SDPA call per layer")
    return out, capture[0]


# ---- Reconstruct sampled probabilities without changing native evaluation
def _distribution(t: Projections, ids: Tensor) -> Tensor:
    q, key, _ = t
    dots = q[0, :, ids].float() @ key[0].float().transpose(-1, -2)
    return (dots / sqrt(q.size(-1))).softmax(-1)


def _measures(off: Projections, on: Projections, ids: Tensor, similarity: Tensor, moments: Tensor) -> dict:
    p0, p1 = _distribution(off, ids), _distribution(on, ids)
    dp = p1 - p0
    v0 = off[-1][0].float()
    dv = on[-1][0].float() - v0
    routing, content, interaction = dp @ v0, p0 @ dv, dp @ dv

    def norm(a: Tensor) -> Tensor:
        return a.square().sum((0, 2)).sqrt()

    # Norms are relative to the whole head-concatenated input to the output projection.
    scale = norm(p0 @ v0).clamp_min(1.e-8)
    delta, base = dp.mean(0), p0.mean(0)
    mass, initial = delta @ moments, base @ moments
    self_change = delta[torch.arange(len(ids), device=ids.device), ids.clamp(max=delta.size(1)-1)]
    entropy = (torch.special.entr(p1) - torch.special.entr(p0)).sum(-1).mean(0)
    row = dict(tv=.5 * dp.abs().sum(-1).mean(0), entropy=entropy, cosine=(delta * similarity).sum(1),
               self=self_change * (ids < delta.size(1)), norm_a=norm(routing) / scale, norm_v=norm(content) / scale,
               norm_cross=norm(interaction) / scale, norm_total=norm(routing + content + interaction) / scale)
    row.update(mass=mass, base_mass=initial)
    return row


def _plus(x: Tensor, d: Tensor, sign: int) -> Tensor:
    return (x.float() + sign * d).to(x.dtype)


def _direct(
    block: nn.Module, x: Tensor, k: int, rope: nn.Module | None, name: str, d: Tensor,
) -> Tensor:
    # The identity component of D remains present in h_l iff the residual switch is on.
    r = int("r" in name or name.startswith("no"))
    q = int("a" in name or name in ("q", "nok"))
    key = int("a" in name or name in ("k", "noq"))
    value = int("v" in name or name.startswith("no"))
    other = _plus(x, d, 1 - 2 * r)
    _, alt = _project(block, other, k, rope, capture_only=True)
    switches = (q, key, value)

    def expose(*native: Tensor) -> tuple:
        return tuple(a if switch != r else b for switch, a, b in zip(switches, alt, native, strict=True))

    return _project(block, x, k, rope, expose)[0]


def _clamp(
    block: nn.Module, x: Tensor, k: int, rope: nn.Module | None, name: str, donor: Projections,
) -> Tensor:
    def replay(q: Tensor, key: Tensor, v: Tensor) -> Projections:
        if name.endswith("_a"):
            return donor[0], donor[1], v
        return q, key, donor[2]
    return _project(block, x, k, rope, replay)[0]


# ---- All counterfactuals remain in their own evolving residual streams
@torch.no_grad()
def intervene(
    pred: nn.Module,
    off: Tensor,
    on: Tensor,
    k: int,
    moments: Tensor,
    finish: Callable[[Tensor], Tensor],
    arms: tuple[str, ...] = ARMS,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Intervene on direct offset access and whole factual donor pathways, separately.

    Parameters
    ----------
    pred : nn.Module
        Frozen native ICL predictor in evaluation mode.
    off, on : Tensor
        Exact pre-ICL sequences, each with the same support labels embedded.
    k : int
        Number of support keys in the fixed order.
    moments : Tensor
        Training-only one-hot labels or standardized target and square, shape (k, c).
    finish : callable
        Task-specific readout of the native decoder tensor.
    arms : tuple
        Optional subset for smoke tests, with both endpoints mandatory.
    """
    assert not pred.training and pred.norm_first and off.shape == on.shape and 0 < k < off.size(1)
    assert len(moments) == k and {"off", "on"} <= set(arms) <= set(ARMS)
    encoder = pred.tf_icl
    ids = sample(k, off.size(1), off.device)
    with torch.autocast(off.device.type, enabled=False):
        d = on.float() - off.float()
        unit = F.normalize(d[0], dim=-1)
        similarity = unit[ids] @ unit[:k].T
    states = {n: on if n in ("r", "ar", "vr", "on", "noq", "nok", "block_a", "block_v") else off for n in arms}
    probes = []
    with attention.flash_attn3_toggle(False):
        for block in encoder.blocks:
            assert block.norm_first
            states["off"], down = _project(block, states["off"], k, encoder.rope)
            states["on"], up = _project(block, states["on"], k, encoder.rope)
            with torch.autocast(off.device.type, enabled=False):
                probes.append(_measures(down, up, ids, similarity, moments.float()))
            for name in arms:
                if name in ("off", "on"):
                    continue
                if name in CLAMPS:
                    donor = up if name.startswith("take") else down
                    states[name] = _clamp(block, states[name], k, encoder.rope, name, donor)
                else:
                    states[name] = _direct(block, states[name], k, encoder.rope, name, d)
            del up, down
    logits = {name: finish(pred.decoder(pred.ln(x))) for name, x in states.items()}
    diagnostics = {key: torch.stack([row[key] for row in probes]) for key in probes[0]}
    diagnostics["ids"] = ids
    return logits, diagnostics
