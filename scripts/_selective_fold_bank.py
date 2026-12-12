"""Cross-fit K logits with one fixed, support-only dictionary.

Use with study_selective_fold_bank.py. One search returns up to 96 distinct
candidate keys per active row. Each virtual fold drops its label mass from
those keys, exact repeats and the ordered prefix. Feature locations are
unlabeled and shared. Calibration folds never create more neural contexts.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch import Tensor

from _selective_crossfit import Geometry, _calibrate
from tabicl._model._anchor_fold import FoldBank, SCALES, WIDTHS


# ---- Folds change only the posterior features before neural prediction
RULES = ("original", "pairedall", "masked", "four", "eight", "strong", "mean", "disjoint")


@torch.no_grad()
def variants(geometry: Geometry, target: Tensor, labels: Tensor) -> Iterator[tuple[str, Tensor]]:
    """Calibrate on visible K inside each fold. Use all K only for Q."""
    k, device = len(labels), target.device
    if not 8 <= k < len(target):
        raise ValueError("Need at least eight active examples and one query")
    bank = FoldBank.build(geometry, target[:k], labels)
    g = geometry.calibration
    total = torch.bincount(g.y.long(), minlength=g.memory.classes)
    rows = torch.arange(len(target), device=device)
    ids, query = rows[:k], rows[k:]
    rng = torch.Generator(device=device).manual_seed(geometry.seed + 143)
    order = torch.randperm(k, generator=rng, device=device)
    active = bank.training(ids[:0])
    external = bank.predict(target[k:])
    design = torch.cat((active, external))
    final = _calibrate(design, labels, total, ids, query)
    for cuts, name in [(2, "masked"), (4, "four"), (8, "eight")]:
        scores = target.new_empty(k, len(total))
        partitions = order.tensor_split(cuts)
        if cuts == 2:
            strong = torch.empty_like(scores)
            only = torch.empty_like(scores)
            mean = torch.zeros_like(final)
            disjoint = bank.training(ids)
        for idx, held in enumerate(partitions):
            source = torch.cat(partitions[:idx] + partitions[idx + 1:])
            inside = bank.training(held)
            if cuts == 2:
                predict = torch.cat((held, query))
                out = _calibrate(torch.cat((inside, external)), labels, total, source, predict)
                scores[held] = out[:len(held)]
                mean += .5 * out[len(held):]
                strong[held] = _calibrate(inside, labels, total, source, held, 240.)
                only[held] = _calibrate(disjoint, labels, total, source, held)
            else:
                scores[held] = _calibrate(inside, labels, total, source, held)
        yield name, torch.cat((scores, final))
        if cuts == 2:
            yield "strong", torch.cat((strong, final))
            yield "mean", torch.cat((scores, mean))
            yield "disjoint", torch.cat((only, final))
