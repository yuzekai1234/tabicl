"""Column-SSL data: prior batch files paired with SSL label files, cut into augmented micro batches.

Label files (``scripts/export_col_ssl_labels.py``) live in their own directory under the same names as the prior
batch files (``batch_XXXXXX.pt``). Each holds a list with one dict per dataset, in the order of the batch file, over
N = d + 1 entries: the d feature columns in the order TabICL sees them, then Y (the convention of the graph exports):

    merge     (N,)   int      C2: merge type of the column's SCM node, -1 = no label
    conv      (N,)   int      C4 / Y1: the column's own converter, -1 = no label
    hop       (N, N) int      R1 / C1: raw hop distance on the column-level graph (0 = same SCM node,
                              HOP_DISCONNECTED = no path), symmetric, diagonal -1; binned into classes at load time
    strength  (N, N) float32  R2a / C1b: share of the downstream column's variation driven by the other, symmetric,
                              NaN where neither column's node function reads the other directly
    func      (N, N) int      R2b: function type on the direct link, symmetric, -1 = no direct link
    value     (N,)   float32  C5: single-column predictive value, NaN for Y (only priors made by
                              scripts/gen_col_value_prior.py, which counts it on extra rows of the same SCM)
    synergy   (N, N) float32  R3: complement (> 0) / redundancy (< 0) of a feature pair, symmetric, NaN where not
                              computed (a sample of pairs per table)

Class indices and constants are those of ``tabicl.prior.graph_lib._col_graph``. Pair labels are symmetric because all
targets are direction-free. A key that is missing everywhere drops the task; a key missing for some datasets leaves
them unlabelled.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import torch
from torch import Tensor
from torch.utils.data import IterableDataset, get_worker_info

from tabicl.prior._genload import sparse2dense

from ._tasks import bin_hops


# ---- files


def list_batch_files(
    prior_dir: Path, label_dir: Path, max_files: Optional[int] = None
) -> List[Tuple[Path, Path]]:
    """Prior batch files that have a label file, sorted by name, optionally only the first ``max_files``."""
    prior_dir, label_dir = Path(prior_dir), Path(label_dir)
    files = [(f, label_dir / f.name) for f in sorted(prior_dir.glob("batch_*.pt")) if (label_dir / f.name).exists()]
    if not files:
        raise FileNotFoundError(f"No prior batch in {prior_dir} has a label file in {label_dir}")
    return files[:max_files] if max_files else files


def load_prior_file(path: Path) -> Dict[str, Tensor]:
    """Loads a prior batch file as dense padded tensors (same decoding as ``LoadPriorDataset``).

    Returns
    -------
    dict of Tensor
        ``X`` (B, T, H) float, ``y`` (B, T) float, ``d``, ``seq_lens``, ``train_sizes`` (B,) long.
    """
    batch = torch.load(path, map_location="cpu", weights_only=True)
    X, y, d = batch["X"], batch["y"], batch["d"]
    seq_lens, train_sizes, batch_size = batch["seq_lens"], batch["train_sizes"], batch["batch_size"]
    if X.is_nested:
        X, y = X.to_padded_tensor(padding=0.0), y.to_padded_tensor(padding=0.0)
    else:
        X = sparse2dense(X, d.repeat_interleave(seq_lens[0]), dtype=torch.float32).view(batch_size, seq_lens[0], -1)
    return {"X": X.float(), "y": y.float(), "d": d.long(), "seq_lens": seq_lens.long(), "train_sizes": train_sizes.long()}


class SSLBatchFiles(IterableDataset):
    """Yields one prior batch file with its labels at a time, in a shuffled order per epoch.

    Use with ``DataLoader(batch_size=None, collate_fn=passthrough)``; workers read disjoint files. Call ``set_epoch``
    before every epoch. Labels are yielded as numpy arrays: a worker sends every tensor through its own shared-memory
    file descriptor, and the ~64 x 4 small label tensors per file exhaust the default limit of 1024 open files, while
    numpy arrays are simply pickled. ``passthrough`` keeps the default collate from turning them back into tensors.

    Parameters
    ----------
    files : list of (Path, Path)
        Pairs of prior batch file and label file (``list_batch_files``).

    shuffle : bool, default=True

    seed : int, default=0
    """

    def __init__(self, files: Sequence[Tuple[Path, Path]], shuffle: bool = True, seed: int = 0) -> None:
        super().__init__()
        self.files = list(files)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.files)

    def __iter__(self) -> Iterator[dict]:
        order = list(range(len(self.files)))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(order)
        info = get_worker_info()
        if info is not None:
            order = order[info.id :: info.num_workers]
        for k in order:
            prior_file, label_file = self.files[k]
            batch = load_prior_file(prior_file)
            labels = torch.load(label_file, map_location="cpu", weights_only=True)
            if len(labels) != len(batch["d"]):
                raise ValueError(f"{label_file} has {len(labels)} datasets, {prior_file} has {len(batch['d'])}")
            batch["labels"] = [{k: v.numpy() for k, v in row.items()} for row in labels]
            yield batch


def passthrough(item):
    """DataLoader ``collate_fn`` that returns the item unchanged (see ``SSLBatchFiles``)."""
    return item


# ---- micro batches


def micro_batch_indices(seq_lens: Tensor, train_sizes: Tensor, micro_batch_size: int) -> List[Tensor]:
    """Splits the datasets of a batch into micro batches that share ``seq_len`` and ``train_size``.

    Prior groups (``batch_size_per_gp``) already share them; grouping by value keeps this correct for any group size.
    """
    keys = seq_lens * (int(train_sizes.max()) + 1) + train_sizes
    out: List[Tensor] = []
    for k in torch.unique(keys):
        out.extend((keys == k).nonzero().squeeze(1).split(micro_batch_size))
    return out


def collate_labels(
    labels: List[Dict[str, Tensor]], d: Tensor, perm: Tensor, n_cols: int, keys: Sequence[str]
) -> Dict[str, Tensor]:
    """Padded targets in the encoder token layout (token 0 = Y, then the permuted feature columns).

    Parameters
    ----------
    labels : list of dict
        Label dicts of the micro batch (columns in TabICL order, then Y).

    d : Tensor of shape (B,)

    perm : Tensor of shape (B, H)
        ``perm[b, k]`` is the original column shown at position k (valid columns first).

    n_cols : int
        Padded feature width H of the micro batch.

    keys : sequence of str
        Task keys to collate.

    Returns
    -------
    dict of Tensor
        (B, H + 1) or (B, H + 1, H + 1) per key; -1 (int) or NaN (float) where there is no label.
    """
    B, N = len(labels), n_cols + 1
    out: Dict[str, Tensor] = {}
    for key in keys:
        sample = next((row[key] for row in labels if key in row), None)
        if sample is None:
            continue
        sample = torch.as_tensor(sample)
        is_pair, is_float = sample.dim() == 2, sample.is_floating_point()
        shape = (B, N, N) if is_pair else (B, N)
        t = torch.full(shape, float("nan"), dtype=torch.float32) if is_float else torch.full(shape, -1, dtype=torch.long)
        for b, row in enumerate(labels):
            if key not in row:
                continue
            n_feat = int(d[b])
            lab = torch.as_tensor(row[key])  # numpy from SSLBatchFiles or tensors
            if lab.shape[0] != n_feat + 1:
                raise ValueError(f"label '{key}' of dataset {b} covers {lab.shape[0] - 1} features, table has {n_feat}")
            order = torch.cat([torch.tensor([n_feat]), perm[b, :n_feat]])  # Y first
            if is_pair:
                t[b, : n_feat + 1, : n_feat + 1] = lab[order][:, order].to(t.dtype)
            else:
                t[b, : n_feat + 1] = lab[order].to(t.dtype)
        out[key] = t
    return out


def make_micro_batch(
    X: Tensor,
    y: Tensor,
    d: Tensor,
    train_size: int,
    labels: List[Dict[str, Tensor]],
    keys: Sequence[str],
    max_rows: int = 512,
    min_rows: Optional[int] = None,
    permute_cols: bool = True,
    generator: Optional[torch.Generator] = None,
    hop_k: int = 3,
) -> Tuple[Tensor, Tensor, Tensor, Dict[str, Tensor]]:
    """Training rows of a micro batch with row subsampling and column permutation, plus its targets.

    Parameters
    ----------
    X : Tensor of shape (B, T, H_file)
        All rows of the micro batch (same ``train_size`` for every table).

    y : Tensor of shape (B, T)

    d : Tensor of shape (B,)

    train_size : int
        Only rows before it are used (the test rows are never seen by the encoder).

    labels : list of dict
        Label dicts of the micro batch.

    keys : sequence of str
        Task keys to collate.

    max_rows : int, default=512
        At most this many training rows are kept (a random subset per table); bounds TF_row memory.

    min_rows : int, optional
        If given, the number of kept rows is drawn uniformly from ``[min_rows, min(max_rows, train_size)]`` per micro
        batch, so the encoder sees varied sample sizes. If None, ``min(max_rows, train_size)`` rows are kept.

    permute_cols : bool, default=True
        Randomly permute the feature columns of every table (labels follow), so the encoder cannot rely on column
        positions through TF_row's RoPE. Padded columns stay at the end.

    generator : torch.Generator, optional
        For a reproducible augmentation (evaluation).

    hop_k : int, default=3
        Raw hop distances are binned into ``hop_k + 2`` classes (``bin_hops``).

    Returns
    -------
    X : Tensor of shape (B, n, H)
        H = ``d.max()``.

    y : Tensor of shape (B, n)

    d : Tensor of shape (B,)

    targets : dict of Tensor
        See ``collate_labels``.
    """
    B = X.shape[0]
    H = int(d.max())
    X, y = X[:, :train_size, :H], y[:, :train_size]

    hi = min(max_rows, train_size)
    lo = hi if min_rows is None else min(min_rows, hi)
    n_rows = hi if lo == hi else int(torch.randint(lo, hi + 1, (1,), generator=generator))
    if n_rows < train_size:
        rows = torch.rand(B, train_size, generator=generator).argsort(dim=1)[:, :n_rows]
        X = X.gather(1, rows[..., None].expand(-1, -1, H))
        y = y.gather(1, rows)

    valid = torch.arange(H)[None, :] < d[:, None]
    if permute_cols:
        keys_ = torch.rand(B, H, generator=generator)
    else:
        keys_ = torch.arange(H, dtype=torch.float32).expand(B, H) / max(H, 1)
    keys_ = torch.where(valid, keys_, 2.0 + torch.arange(H, dtype=torch.float32))  # padded columns keep the tail
    perm = keys_.argsort(dim=1)
    X = X.gather(2, perm[:, None, :].expand(-1, X.shape[1], -1))

    targets = collate_labels(labels, d, perm, H, keys)
    if "hop" in targets:
        targets["hop"] = bin_hops(targets["hop"], hop_k)
    return X.contiguous(), y.contiguous(), d, targets
