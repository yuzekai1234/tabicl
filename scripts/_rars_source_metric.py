"""Filter the source contrasts of a fixed forecast, on A800 development data.

    bash scripts/run_rars_functional.sh qsrc source_metric first
    bash scripts/run_rars_unified.sh rsrc01 4 4 1 study_rars_reg_functional.py --tag rsrc01 --mode source_metric

The Gram matrices in this module have one row per source, never per example.
The scalar counterpart to each matrix matches its centered reference energy.
"""

from __future__ import annotations

from collections.abc import Iterator
from math import sqrt

import torch
from torch import Tensor

from _rars_rei_recipe import LAMBDA, REAL_LAMBDA, update
from _rars_secant_field import real_parts
from _rars_unified import EvidenceField, _ridge


# ---- Complementary source contractions
def centered(x: Tensor) -> Tensor:
    """Remove the reference mean along rows."""
    return x - x.mean(0)


def factors(basis: Tensor) -> tuple[Tensor, Tensor]:
    """Split a PSD kernel into source modes with a large and a small empirical response."""
    g = basis.size(-1)
    if basis.ndim != 3 or g < 2:
        raise ValueError("At least two sources are required")
    z = centered(basis.double()).flatten(0, 1)
    gram = z.T @ z
    vals, vectors = torch.linalg.eigh(gram)
    reg = gram.trace().clamp_min(1.e-18) / (g-1)
    high = vals.clamp_min(0.) / (vals.clamp_min(0.) + reg)

    def root(s: Tensor) -> Tensor:
        return ((vectors * s.clamp_min(0.).sqrt()) @ vectors.T).to(basis.dtype)

    return root(high), root(1.-high)


def sensitivity(data: Tensor, p: Tensor) -> Tensor:
    """Return rowwise categorical perturbations in the expected log-loss metric."""
    if p.shape != data.shape[:2]:
        raise ValueError("Unexpected probabilities")
    prob = p.unsqueeze(2)
    return prob.sqrt() * (data - (prob * data).sum(1, keepdim=True))


def observables(x: Tensor, contrast: Tensor, p: Tensor | None) -> Iterator[tuple[str, Tensor]]:
    """Estimate group scatter using native, conditional and innovation coordinates."""
    yield "raw", contrast
    if p is not None:
        yield "fisher", sensitivity(contrast, p)
    u = centered(x.float())
    z = centered(contrast.flatten(1))
    remainder = (z-u @ _ridge(u, z)).view_as(contrast)
    yield "innovation", remainder


# ---- Per-fold maps. Total energy and the contrast's own energy are controlled separately.
def transform(
    h: Tensor, field: EvidenceField, common: Tensor, detail: Tensor, p: Tensor | None,
) -> Iterator[tuple[str, Tensor]]:
    """Transform only source disagreements, without pooling receiver folds or queries."""
    k, g = len(field.order), detail.size(2)
    if (len(detail) != len(h) or len(common) != len(h) or detail.ndim != 3 or
            (p is not None and common.shape != detail.shape)):
        raise ValueError("Bad source layout")
    x = h.float() / (h[:k].float().norm().clamp_min(1.e-6)/sqrt(k))
    records: dict[str, Tensor] = {}

    def join(base: Tensor, variation: Tensor) -> Tensor:
        if p is not None:
            return (base + variation).flatten(1)
        return torch.cat((base, variation.flatten(1)), dim=1)

    for ref, dest in [(r, r) for r in field.order.tensor_split(2)] + [(slice(k), slice(k, None))]:
        train, test = detail[ref], detail[dest]
        mass = centered(field.scores[ref].float()).norm()
        amplitude = centered(train).norm()

        def put(name: str, a: Tensor, b: Tensor, normalize: bool = True) -> None:
            left, right = join(common[ref], a), join(common[dest], b)
            if name not in records:
                records[name] = h.new_empty((len(h), right.size(1)), dtype=torch.float32)
            if normalize:
                gain = (mass / centered(left).norm().clamp_min(1.e-7)).clamp_max(100.)
                right = gain * right
            records[name][dest] = right

        put("direct", train, test, False)
        put("same", train, test)
        put("no_detail", torch.zeros_like(train), torch.zeros_like(test))
        for source, b in observables(x[ref], train, p[ref] if p is not None else None):
            for label, matrix in zip(("high", "low"), factors(b), strict=True):
                if matrix.shape != (g, g):
                    raise ValueError("Unexpected kernel shape")
                name = source+"_"+label
                a = train @ matrix
                put(name, a, test @ matrix)
                scale = centered(a).norm() / amplitude.clamp_min(1.e-12)
                put(name+"_scalar", train*scale, test*scale)
    yield from records.items()


def proposals(
    h: Tensor, field: EvidenceField, base: Tensor, deviations: Tensor, prob: Tensor | None, lam: float,
) -> Iterator[tuple[str, Tensor]]:
    """Use the unchanged augmented inverse and native label embedding for every candidate."""
    yield "old", update(h, field, lam=lam)
    for name, scores in transform(h, field, base, deviations, prob):
        if scores.size(1) >= h.size(1):
            raise ValueError("Too many coordinates")
        changed = EvidenceField(scores, field.order, field.confidence)
        yield name, update(h, changed, lam=lam)


# ---- Only the grouping of a fixed evidence field is task-dependent
def categorical(h: Tensor, field: EvidenceField, logits: Tensor) -> Iterator[tuple[str, Tensor]]:
    """Group the locked field by readout source for every original class."""
    prob = logits.float().softmax(1)
    terms = field.scores.reshape(*prob.shape, -1)
    mean = terms.mean(2, keepdim=True).expand_as(terms)
    yield from proposals(h, field, mean, terms-mean, prob, LAMBDA)


def continuous(
    h: Tensor, field: EvidenceField, predictions: Tensor, weights: Tensor,
) -> Iterator[tuple[str, Tensor]]:
    """Represent deviations using the original fold-specific linear forecast."""
    z = field.scores[:, 0].double()
    _, shared = real_parts(z, predictions.double(), weights.double(), field.order)
    deviations = (shared-shared.mean(1, keepdim=True)) * sqrt(shared.size(1))
    yield from proposals(h, field, field.scores, deviations[:, None, :].float(), None, REAL_LAMBDA)
