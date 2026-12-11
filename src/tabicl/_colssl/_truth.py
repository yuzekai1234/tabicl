"""Encode exported SCM labels for the column injector."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from tabicl.prior.graph_lib._col_graph import CONVERTERS, FUNC_TYPES, MERGE_TYPES

from ._tasks import bin_hops

TRUTH_TASKS = {
    "C2": ("col_h", "merge", len(MERGE_TYPES)),
    "C4": ("col_h", "conv", len(CONVERTERS)),
    "Y1": ("col_h", "conv", len(CONVERTERS)),
    "C5": ("col_h", "value", 1),
    "C1": ("y_rel", "hop", 5),
    "R1": ("pair_z", "hop", 5),
    "R2b": ("pair_z", "func", len(FUNC_TYPES)),
    "R3": ("pair_z", "synergy", 1),
}


def truth_dims(tasks: Sequence[str]) -> tuple[int, int]:
    """Return the input dimensions for a nonempty, ordered list of distinct tasks.

    Parameters
    ----------
    tasks : sequence of str
        Task IDs in channel order within each slot.

    Returns
    -------
    tuple of int
        Column width and shared relation width. The latter fits both relation slots.
    """
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Expected a nonempty list of distinct column truth tasks.")
    widths = dict.fromkeys(("col_h", "y_rel", "pair_z"), 0)
    for task in tasks:
        if task not in TRUTH_TASKS:
            raise ValueError(f"Unknown column truth task {task!r}. Choose from {', '.join(TRUTH_TASKS)}.")
        slot, _, width = TRUTH_TASKS[task]
        widths[slot] += width + 1
    return max(1, widths["col_h"]), max(1, widths["y_rel"], widths["pair_z"])


def build_truth_batch(
    labels: Sequence[dict[str, Tensor]],
    d: Tensor,
    n_cols: int,
    tasks: Sequence[str],
    device: torch.device | str | None = None,
) -> dict[str, Tensor]:
    """Pack one micro batch of exported labels for ColInjector.

    Parameters
    ----------
    labels : sequence of dict
        Labels in table order, with features first and Y last for each table.
    d : Tensor of shape (B,)
        Number of real features in each table before padding.
    n_cols : int
        Width of X after padding and micro batch truncation.
    tasks : sequence of str
        Task IDs in channel order within each slot.
    device : torch.device or str, optional
        Destination device for the packed tensors.

    Returns
    -------
    dict of Tensor
        The real-column mask and float32 col_h, y_rel and pair_z tensors.
    """
    col_dim, pair_dim = truth_dims(tasks)
    counts = d.tolist()
    if len(labels) != len(counts) or any(not 0 <= count <= n_cols for count in counts):
        raise ValueError("Truth labels and feature counts must match the micro batch and padded width.")

    shape = (len(labels), n_cols)
    cols = {
        "col_mask": torch.zeros(shape, dtype=torch.bool),
        "col_h": torch.zeros((*shape, col_dim), dtype=torch.float32),
        "y_rel": torch.zeros((*shape, pair_dim), dtype=torch.float32),
        "pair_z": torch.zeros((*shape, n_cols, pair_dim), dtype=torch.float32),
    }
    for b, (record, count) in enumerate(zip(labels, counts)):
        cols["col_mask"][b, :count] = True
        offsets = dict.fromkeys(("col_h", "y_rel", "pair_z"), 0)
        for task in tasks:
            slot, key, width = TRUTH_TASKS[task]
            start = offsets[slot]
            offsets[slot] += width + 1
            if key not in record:
                continue  # Legacy exports can omit value and synergy.

            target = record[key]
            n = count + 1
            expected = (n, n) if key in ("hop", "func", "synergy") else (n,)
            if target.shape != expected:
                raise ValueError(f"Dataset {b}: {key} has shape {tuple(target.shape)}, expected {expected} for d={count}.")
            if task == "C1":
                target = target[:count, count]
            elif task == "Y1":
                target = target[count].expand(count)
            elif slot == "pair_z":
                target = target[:count, :count]
            else:
                target = target[:count]

            if key == "hop":
                target = bin_hops(target, 3)
            if key in ("value", "synergy"):
                valid = ~target.isnan()
                values = target.masked_fill(~valid, 0).unsqueeze(-1)
            else:
                valid = target >= 0
                values = F.one_hot(target.long().masked_fill(~valid, 0), width) * valid.unsqueeze(-1)
            encoded = torch.cat((values, valid.unsqueeze(-1)), dim=-1)
            channels = slice(start, start + width + 1)
            if slot == "pair_z":
                diagonal = torch.arange(count)
                encoded[diagonal, diagonal] = 0
                cols[slot][b, :count, :count, channels] = encoded
            else:
                cols[slot][b, :count, channels] = encoded

    return {key: value.to(device) for key, value in cols.items()}
