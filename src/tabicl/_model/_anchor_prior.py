"""A class-count projection of the missing support measure."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ._anchor_memory import _complement
from ._anchor_weighted import weighted_view
from .tabicl import TabICL


@dataclass
class PriorMass:
    """Observed class prevalence and the total label mass per retained support."""

    weights: Tensor
    shift: Tensor
    prior: Tensor
    population: int

    @classmethod
    @torch.no_grad()
    def fit(cls, y: Tensor, ids: Tensor, probes: Tensor, classes: int) -> PriorMass:
        """Estimate how many visible rows each selected class member represents."""
        if (y.ndim != 1 or ids.ndim != 1 or probes.ndim != 1 or not len(ids) or classes < 2
                or torch.cat((ids, probes)).unique().numel() != len(ids) + len(probes)):
            raise ValueError("Invalid disjoint support set")
        indices = _complement(probes[None], len(y))[0]
        observed = torch.bincount(y[indices].long(), minlength=classes).float()
        selected = torch.bincount(y[ids].long(), minlength=classes).float()
        if ((observed > 0) & (selected == 0)).any():
            raise ValueError("At least one selected support is needed per visible class")
        # Absent classes have no keys. Smoothing only applies to output controls.
        weights = observed[y[ids].long()] / selected[y[ids].long()]
        prior = (observed + .5).log()
        shift = prior - (selected + .5).log()
        return cls(weights, shift - shift.mean(), prior - prior.mean(), len(indices))

    def apply(self, model: TabICL, mode: str, seed: int) -> TabICL:
        """Independently test the key bias, its location, its strength and the SSMax length."""
        if mode == "plain":
            return model
        if mode not in ("column", "deep", "both", "half", "halfcol", "shuffled", "long", "length"):
            raise ValueError("Unknown prior correction")
        mass = self.weights
        length = None
        if mode in ("length", "long"):
            length = self.population
        if mode == "length":
            mass = torch.ones_like(mass)
        if mode in ("half", "halfcol"):
            mass = mass.sqrt()
        if mode == "shuffled":
            gen = torch.Generator(device=mass.device).manual_seed(seed + 4117)
            mass = mass[torch.randperm(len(mass), device=mass.device, generator=gen)]
        return weighted_view(
            model, mass / mass.mean(), length, columns=mode != "deep", deep=mode not in ("column", "halfcol"),
        )
