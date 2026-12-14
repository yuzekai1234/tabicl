"""Run same-bank calibration controls with the deployed exact U cell dictionary."""

from __future__ import annotations

from typing import Protocol

import torch
from torch import Tensor

from tabicl._model._anchor_exact import KeyMemory, MAX_AXES, PSEUDO, _counts, _encode, _position, _screen
from tabicl._model._anchor_fold import FoldBank, FoldReadout
from tabicl._model._anchor_posterior import RowMessage


# ---- Same calibration mask for the old and enlarged evidence matrices
class _ExtraEvidence(Protocol):
    prior: Tensor

    @property
    def width(self) -> int: ...

    def read(self, target: Tensor) -> Tensor: ...


def _augment(basic: Tensor, extra: Tensor | None, width: int) -> Tensor:
    return basic if not width else torch.cat((basic, extra[:, :, :width]), dim=2)


@torch.no_grad()
def _messages(
    bank: FoldBank, memory: _ExtraEvidence, xq: Tensor, widths: dict[str, int],
) -> dict[str, RowMessage]:
    geo = bank.geometry
    labels, k = bank.y, len(bank.y)
    classes = len(memory.prior)
    if not widths or any(w < 0 or w > memory.width for w in widths.values()):
        raise ValueError("Invalid set of evidence widths")
    extra = memory.read(bank.x)
    count = torch.bincount(geo.calibration.y.long(), minlength=classes)
    rng = torch.Generator(device=labels.device).manual_seed(geo.seed + 143)
    order = torch.randperm(k, generator=rng, device=labels.device)
    first, second = order.tensor_split(2)
    scores = {tag: bank.x.new_empty(k + len(xq), classes, dtype=torch.float32) for tag in widths}
    for source, held in ((first, second), (second, first)):
        basic = bank.training(held)
        for tag, width in widths.items():
            terms = _augment(basic, extra, width)
            readout = FoldReadout.fit(terms[source], labels[source], count, k)
            scores[tag][held] = readout.apply(terms[held])
    basic = bank.training(order[:0])
    final = {
        tag: FoldReadout.fit(_augment(basic, extra, width), labels, count, k)
        for tag, width in widths.items()
    }
    q_terms = bank.predict(xq)
    more = memory.read(xq)
    for tag, width in widths.items():
        scores[tag][k:] = final[tag].apply(_augment(q_terms, more, width))
    return {tag: RowMessage(value, k, .5, fold_order=order) for tag, value in scores.items()}
