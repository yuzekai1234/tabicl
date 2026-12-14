"""Probe feedforward transformation, direct decoder access and timing of residual evidence.

Use via study_rars_pulse.py and study_rars_reg_pulse.py on internal data.
The schedules require only one native attention pass per layer per arm.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn

from tabicl._model import attention


FACTOR = ("off", "attn", "ff", "both", "head", "attn_head", "ff_head", "on")
TIMING = ("ff1", "ff2", "ff3", "ff4", "ff5", "ff6", "ff7", "ff8", "ff9", "ff10", "ff11", "ff12",
          "ff_front", "ff_mid", "ff_back", "front", "mid", "back", "after1", "after2", "after4",
          "before4", "before8", "preff", "preff2", "preff4", "preff8")
ARMS = FACTOR + TIMING


def _switches(name: str, layer: int) -> tuple[bool, bool, bool]:
    if name in FACTOR:
        val = FACTOR.index(name)
        return bool(val & 1), bool(val & 2), bool(val & 4)
    if name in TIMING:
        if name.startswith("ff") and name[2:].isdigit():
            return False, layer + 1 == int(name[2:]), False
        if name.startswith("after"):
            later = layer >= int(name[5:])
            return later, later, True
        if name.startswith("before"):
            earlier = layer < int(name[6:])
            return earlier, earlier, False
        if name.startswith("preff"):
            return layer >= int(name[5:] or 1), True, True
        window = layer // 4 == ("front", "mid", "back").index(name.split("_")[-1])
        return window and not name.startswith("ff"), window, False
    raise ValueError(name)


def _shift(x: Tensor, d: Tensor, active: bool, carry: bool) -> Tensor:
    if active == carry:
        return x
    return (x.float() + d if active else x.float() - d).to(x.dtype)


@torch.no_grad()
def pulse(
    pred: nn.Module, off: Tensor, on: Tensor, k: int, finish: Callable, arms: tuple = ARMS,
) -> dict:
    """Control direct reads of the displacement in attention, FFN and decoder.

    The identity stream carries the offset iff the decoder has access. Any
    induced changes in the attention or FFN output flow through later layers.
    """
    assert not pred.training and pred.norm_first and off.shape == on.shape
    enc = pred.tf_icl
    assert len(enc.blocks) == 12
    d = on.float() - off.float()
    outputs = {}
    with attention.flash_attn3_toggle(False):
        for name in arms:
            x = on if _switches(name, 0)[2] else off
            for j, block in enumerate(enc.blocks):
                a, f, r = _switches(name, j)
                assert block.norm_first
                norm = block.norm1(_shift(x, d, a, r))
                keys = norm[:, :k]
                x = x + block._attn_block(norm, keys, keys, rope=enc.rope)
                x = x + block._ff_block(block.norm2(_shift(x, d, f, r)))
            outputs[name] = finish(pred.decoder(pred.ln(x)))
    return outputs
