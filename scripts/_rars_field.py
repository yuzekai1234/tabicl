"""Mechanism probes on the frozen ICL inputs, with U posteriors held fixed.

    bash scripts/run_rars_lab.sh fields1 8 label --source cat joint sparse
    bash scripts/run_rars_lab.sh fields2 8 attention --source joint sparse
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from typing import Iterator

import torch
from torch import Tensor

from _rars_design import _observation
from _rars_lab import View
from _rars_probe import _rms, inputs


# ---- Label-aligned and class-geometry residuals
def _label(v: View, z: Tensor, y: Tensor, mapping: Tensor) -> dict[str, Tensor]:
    k = v.k
    p = z.softmax(-1)
    freq = (torch.bincount(y, minlength=z.shape[1]) + .5) / (k + .5 * z.shape[1])
    eye = torch.nn.functional.one_hot(y, z.shape[1]).float()
    x = v.h[0].float() - v.h[0, :k].float().mean(0)
    c = eye.T @ x[:k] / eye.sum(0).clamp_min(1)[:, None]
    b = v.pred.y_encoder(mapping[None].float())[0].float()
    b = b - (b * freq[:, None]).sum(0)
    out = {}
    for tag, direction, scales in (
        ("label", b, (.05, .15, .35, .75, 1.5)), ("mean", c, (.25, .5, 1., 2.)),
    ):
        delta = ((p - freq) @ direction)[None]
        for scale in scales:
            out[f"{tag}_{scale}"] = v.forward(scale * delta)
        delta[:, :k].zero_()
        for scale in scales[1:-1]:
            out[f"{tag}_q_{scale}"] = v.forward(scale * delta)
    return out


@contextmanager
def _modify(v: View, bias: Tensor, layers: tuple[int, ...]) -> Iterator[None]:
    called = []

    def add(m, args, kwargs):
        if kwargs.get("attn_mask") is not None or args[0].shape[1] != len(bias):
            raise ValueError("Unexpected attention call")
        called.append(m)
        return args, dict(kwargs, attn_mask=bias)

    blocks = v.pred.tf_icl.blocks
    hooks = [blocks[i].attn.register_forward_pre_hook(add, with_kwargs=True) for i in layers]
    try:
        yield
        if len(called) != len(layers):
            raise ValueError("Missing intervention")
    finally:
        for hook in hooks:
            hook.remove()


# ---- Small-scale diagnostics only. Large dense bias matrices are not necessary for the final model.
def _attention(v: View, z: Tensor, y: Tensor) -> dict[str, Tensor]:
    k = v.k
    p = z.softmax(-1)
    freq = (torch.bincount(y, minlength=z.shape[1]) + .5) / (k + .5 * z.shape[1])
    ratio = p / freq
    out = {}
    for tag in ("label", "smooth", "root"):
        if tag == "label":
            value = ratio[:, y].clamp(.05, 20.).log()
        elif tag == "smooth":
            value = (ratio @ p[:k].T).clamp(.05, 20.).log()
        else:
            value = 4. * (p.sqrt() @ p[:k].sqrt().T - 1.)
        for window, layers in (("first", (0,)), ("early", (0, 1, 2)), ("all", tuple(range(12)))):
            for strength in (.25, .75, 1.5):
                with _modify(v, (strength * value).half(), layers):
                    out[f"{tag}_{window}_{strength}"] = v.forward()
        value[:k].zero_()
        for strength in (.25, .75):
            with _modify(v, (strength * value).half(), (0, 1, 2)):
                out[f"{tag}_q_{strength}"] = v.forward()
    return out


def study(args: argparse.Namespace, idx: int, data: dict, model, vs: list[View], raw: Tensor) -> dict:
    """Pair the same evidence with different frozen context operations."""
    bank = inputs(args, idx, data)
    out = Counter()
    if args.mode == "attention" and vs[0].k > 3800:
        return out
    for source in args.source:
        for i, v in enumerate(vs):
            z = _observation(source, bank, i, v)
            if source == "sparse":
                y, mapping = v.y[data["ids"]].long(), torch.arange(v.c, device=z.device)
            else:
                y, mapping = data["labels"][data["ids"]], v.mapping
            arms = _label(v, z, y, mapping) if args.mode == "label" else _attention(v, z, y)
            for name, pred in arms.items():
                out[source + "/" + name] += pred[:, v.mapping]
            out[source + "/control"] += data["views"][i]["raw"][:, v.mapping]
    return out
