"""Stage-1 classifier prior with column predictive-value labels (C5 / R3 of docs/delevopment/col_ssl_tasks.csv).

For every dataset, ``n_extra`` further rows are drawn from the *same* fitted SCM (frozen re-sampling of
``scripts/oracle_headroom.py``: same post-processing, column permutation and dropped constant columns as the table).
The encoder never sees them; the labels are counting estimates on them, no model involved:

    L(S)  mean held-out logloss of p(y | x_S) estimated by counting: the columns in S (at most two) are cut into
          quantile bins on the first half of the extra rows, p(y | cell) are the smoothed class frequencies per cell
          there, and the logloss is taken on the second half
    C5_i  (L(∅) - L({i})) / L(∅)                                  single-column predictive value
    R3_ij ([L({i}) - L({i,j})] - [L(∅) - L({j})]) / L(∅)          > 0 complementary, < 0 redundant, symmetric

Cells: a column with few distinct values gets one cell per value (up to ``MAX_CAT`` for C5, ``PAIR_MAX_CAT`` for R3),
so rare categories are not merged; other columns get quantile bins: up to ``N_BINS`` for C5 and coarser ones for R3
(``_pair_bins``), both fewer when the non-majority classes are rare (``_col_bins``: otherwise the cells hold too few
minority rows and the labels of rare-class tables are mostly noise). R3 uses its bins for L({i}), L({j}) and the
L({i,j}) grid alike, so both terms of the difference share one discretization.

Count tables overfit their fit half, more so with more cells, which biases R3 towards redundancy (about -0.03 for
unrelated pairs at 8k fit rows). Every estimate is therefore corrected by the same estimate with
the column's rows permuted (an uninformative column with the same cells); for R3 the correction averages permuting
i and permuting j, so the label does not depend on the pair's order. R3 is computed for ``N_PAIRS`` feature pairs per
table (all pairs if there are fewer): half drawn among the ``TOP_K`` columns with the highest C5, half at random from
the rest. Binning only keeps information, so a near-zero value means "no evidence of value at this resolution".

Outputs in ``--out_dir`` (standard prior format, readable by ``LoadPriorDataset`` / ``tabicl._colssl``):
    batch_XXXXXX.pt            prior batch (written last: a complete batch file means a complete batch)
    batch_XXXXXX_graphs.pkl    graph records (as ``--save_graphs True``), for the structural SSL labels
    batch_XXXXXX_value.pt      list with one dict per dataset over N = d + 1 entries (features in TabICL order,
                               then Y): ``value`` (N,) float32 C5, NaN for Y; ``synergy`` (N, N) float32 R3,
                               symmetric, NaN where not computed
``scripts/export_col_ssl_labels.py run`` merges the value files into the SSL label files.

Usage (on the server, in tmux, from /data/yzk/tabicl so that scripts/ is importable):
    python scripts/gen_col_value_prior.py check --n 64                   # reliability / bias / timing
    python scripts/gen_col_value_prior.py gen --out_dir $DATA_ROOT/prior/clf_stage1_value_gp16 \
        --num_batches 1000 --workers 100
    python scripts/gen_col_value_prior.py gen --out_dir $DATA_ROOT/prior/clf_stage1_value_val_gp16 \
        --num_batches 20 --workers 20 --seed 77000000
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

import oracle_headroom as oh  # scripts/ is sys.path[0] when run as python scripts/gen_col_value_prior.py

N_EXTRA = 16_000  # extra rows per dataset: 8k to fit the counts, 8k to evaluate
CHUNK = 4_000
N_BINS = 32  # quantile bins per column for C5 (at most; see _col_bins)
RARE_MIN_COUNT = 10  # C5: aim at >= this many non-majority fit rows per bin
MAX_CAT = 256  # C5: columns with at most this many distinct values get one cell per value (categorical sizes <= 200)
PAIR_BINS = (4, 16)  # bounds of the per-column bins of the R3 grids
PAIR_MAX_CAT = 32  # R3 grids: one cell per value up to this many distinct values
PAIR_MIN_COUNT = 8  # R3 grid: aim at >= this many fit rows per cell and class
N_PAIRS = 64
TOP_K = 12
ALPHA = 1.0  # smoothing: ALPHA * n_classes pseudo-rows per cell, spread by the class prior
MIN_L0 = 1e-3  # tables whose class prior is almost deterministic get no labels
SEED = 52_000_000  # far from the seeds of the oracle sets (batch seeds are SEED + batch index)
N_NULL = 16  # check: known-null copies per table


# ---- counting estimates


def _codes(x: np.ndarray, half: int, n_bins: int, max_cat: int) -> Tuple[np.ndarray, int]:
    """Cell of every row, defined on the fit half.

    A column with at most ``max_cat`` distinct values in the fit half gets one cell per value, plus one for values
    the fit half lacks: quantile edges would merge a rare value with its neighbors (a binary column with 1% ones
    has all its inner quantiles at 0, so a column that predicts a rare class perfectly would get C5 = 0). Other
    columns get ``n_bins`` quantile bins.
    """
    uniq = np.unique(x[:half])
    if len(uniq) <= max_cat:
        idx = np.minimum(np.searchsorted(uniq, x), len(uniq) - 1)
        return np.where(uniq[idx] == x, idx, len(uniq)), len(uniq) + 1
    edges = np.unique(np.quantile(x[:half], np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.searchsorted(edges, x, side="right"), len(edges) + 1


def _logloss(cell: np.ndarray, n_cells: int, y: np.ndarray, half: int, prior: np.ndarray) -> float:
    """Held-out logloss of the smoothed per-cell class frequencies (fit on rows < half, evaluated on the rest)."""
    k = len(prior)
    counts = np.bincount(cell[:half] * k + y[:half], minlength=n_cells * k).reshape(n_cells, k)
    m = ALPHA * k
    p = (counts + m * prior) / (counts.sum(axis=1, keepdims=True) + m)
    return float(-np.log(p[cell[half:], y[half:]]).mean())


def _minority(half: int, prior: np.ndarray) -> float:
    """Fit rows outside the majority class: what the cells have to resolve."""
    return half * (1.0 - float(prior.max()))


def _col_bins(half: int, prior: np.ndarray) -> int:
    """C5 quantile bins: N_BINS, fewer when the non-majority rows are scarce. With 1% positives and 32 bins every bin
    holds 2-3 positives and C5 of a pure-noise column spreads with sd 0.06 (0.001 with balanced classes)."""
    return int(np.clip(_minority(half, prior) / RARE_MIN_COUNT, 4, N_BINS))


def _pair_bins(half: int, prior: np.ndarray) -> int:
    """R3 grid bins per column: >= PAIR_MIN_COUNT fit rows per cell and class, and per cell of non-majority rows."""
    cells = min(half / (PAIR_MIN_COUNT * len(prior)), _minority(half, prior) / PAIR_MIN_COUNT)
    return int(np.clip(np.sqrt(cells), *PAIR_BINS))


def select_pairs(value: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Feature pairs (i < j) for R3: all if few, else half among the TOP_K columns by C5 and half at random."""
    d = len(value)
    iu = np.stack(np.triu_indices(d, k=1), axis=1)
    if len(iu) <= N_PAIRS:
        return iu
    top = np.argsort(-np.nan_to_num(value, nan=-np.inf))[: min(TOP_K, d)]
    is_top = np.isin(iu[:, 0], top) & np.isin(iu[:, 1], top)
    top_idx = np.flatnonzero(is_top)
    take_top = rng.choice(top_idx, size=min(N_PAIRS // 2, len(top_idx)), replace=False)
    rest = np.setdiff1d(np.arange(len(iu)), take_top)
    take_rest = rng.choice(rest, size=N_PAIRS - len(take_top), replace=False)
    return iu[np.sort(np.concatenate([take_top, take_rest]))]


def value_labels(
    x: np.ndarray, y: np.ndarray, n_classes: int, rng: np.random.Generator, pairs: Optional[np.ndarray] = None
) -> Dict[str, Any]:
    """C5 / R3 of one table from rows of its SCM that the encoder never sees.

    Parameters
    ----------
    x : ndarray of shape (n, d)
        Extra rows, columns in TabICL order.

    y : ndarray of shape (n,)
        Class indices.

    n_classes : int

    rng : numpy Generator
        For the random half of the R3 pairs.

    pairs : ndarray of shape (P, 2), optional
        Use these pairs instead of selecting them (reliability check).

    Returns
    -------
    dict
        ``value`` (d + 1,) and ``synergy`` (d + 1, d + 1) float32 arrays (see the module docstring), ``pairs`` and
        ``L0``.
    """
    n, d = x.shape
    half = n // 2
    y = y.astype(np.int64)
    value = np.full(d + 1, np.nan, dtype=np.float32)
    synergy = np.full((d + 1, d + 1), np.nan, dtype=np.float32)
    prior = (np.bincount(y[:half], minlength=n_classes) + ALPHA) / (half + ALPHA * n_classes)
    L0 = float(-np.log(prior[y[half:]]).mean())
    if L0 < MIN_L0 or d == 0:
        return {"value": value, "synergy": synergy, "pairs": np.zeros((0, 2), dtype=np.int64), "L0": L0}

    # Finite fit rows make every count table overfit, more so with more cells (an uninformative pair grid looks
    # worse than its two marginals). Each estimate is therefore corrected by the same estimate with the column's rows
    # permuted (same cell sizes, no information): unbiased for uninformative columns / pairs.
    perm = rng.permutation(n)
    L1 = np.empty(d)
    nb1 = _col_bins(half, prior)
    for j in range(d):
        c, k = _codes(x[:, j], half, nb1, MAX_CAT)
        L1[j] = _logloss(c, k, y, half, prior) - _logloss(c[perm], k, y, half, prior) + L0
    value[:d] = (L0 - L1) / L0

    if pairs is None:
        pairs = select_pairs(value[:d], rng)
    nb = _pair_bins(half, prior)
    codes = {j: _codes(x[:, j], half, nb, PAIR_MAX_CAT) for j in np.unique(pairs)}
    L1p = {j: _logloss(c, k, y, half, prior) for j, (c, k) in codes.items()}

    def null(a: int, b: int) -> float:
        """L({a}) + L({b'}) - L({a, b'}) - L(∅) with b's rows permuted (an uninformative b' of b's cells)."""
        (ca, ka), (cb, kb) = codes[a], codes[b]
        cb0 = cb[perm]
        return L1p[a] + _logloss(cb0, kb, y, half, prior) - _logloss(ca * kb + cb0, ka * kb, y, half, prior) - L0

    for i, j in pairs:
        (ci, ki), (cj, kj) = codes[i], codes[j]
        v = L1p[i] + L1p[j] - _logloss(ci * kj + cj, ki * kj, y, half, prior) - L0
        # permuting j alone would make the label depend on the pair's order: average both directions
        v0 = 0.5 * (null(i, j) + null(j, i))
        synergy[i, j] = synergy[j, i] = (v - v0) / L0
    return {"value": value, "synergy": synergy, "pairs": pairs, "L0": L0}


# ---- generator


class ValueGraphPrior(oh.OracleGraphPrior):
    """``OracleGraphPrior`` that turns the extra rows into C5 / R3 right away (``record["_value"]``) and drops them."""

    def generate_dataset(self, params: Dict[str, Any]):
        X, y, d, record = super().generate_dataset(params)
        orc = record.pop("_oracle")
        x_extra = orc["x_extra"].numpy()
        if x_extra.shape[1] != int(d):
            raise RuntimeError(f"extra rows have {x_extra.shape[1]} columns, the table has {int(d)}")
        lab = value_labels(x_extra, orc["y_extra"].numpy(), orc["n_classes"], np.random.default_rng(
            np.random.randint(2**31)))
        record["_value"] = {"value": torch.from_numpy(lab["value"]), "synergy": torch.from_numpy(lab["synergy"])}
        return X, y, d, record


def _gen_batch(job: Tuple[int, str, int, int, int]) -> str:
    batch_idx, out_dir, n_extra, chunk, seed = job
    out = Path(out_dir)
    stem = out / f"batch_{batch_idx:06d}"
    if Path(f"{stem}.pt").exists():
        return f"{batch_idx}: exists"
    t0 = time.time()
    torch.set_num_threads(1)
    oh._seed(seed + batch_idx)
    prior = ValueGraphPrior(n_extra=n_extra, chunk=chunk, config=oh._stage1_config(), device="cpu", **oh.STAGE1_PRIOR)
    X, y, d, seq_lens, train_sizes, rec_bytes = prior.get_batch()
    records = pickle.loads(rec_bytes)
    values = [r.pop("_value") for r in records]

    for suffix, write in (
        ("_value.pt", lambda p: torch.save(values, p)),
        ("_graphs.pkl", lambda p: p.write_bytes(pickle.dumps(records))),
        (".pt", lambda p: torch.save(
            {"X": X, "y": y, "d": d, "seq_lens": seq_lens, "train_sizes": train_sizes, "batch_size": len(d)}, p)),
    ):  # fmt: skip
        tmp = Path(f"{stem}{suffix}.tmp")
        write(tmp)
        tmp.replace(f"{stem}{suffix}")
    return f"{batch_idx}: {time.time() - t0:.0f}s"


def cmd_gen(args: argparse.Namespace) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        oh.STAGE1_PRIOR, prior_type="graph_scm", regression=False, save_graphs=True, graph_noise=False,
        n_extra=args.n_extra, seed=args.seed, prior_config=oh._stage1_config().__dict__,
        value_labels=dict(n_bins=N_BINS, max_cat=MAX_CAT, pair_bins=PAIR_BINS, pair_max_cat=PAIR_MAX_CAT,
                          rare_min_count=RARE_MIN_COUNT, pair_min_count=PAIR_MIN_COUNT, n_pairs=N_PAIRS, top_k=TOP_K,
                          alpha=ALPHA, min_l0=MIN_L0,
                          null_correction="row permutation, R3 averaged over both columns"),
        note="column predictive-value labels, scripts/gen_col_value_prior.py",
    )  # fmt: skip
    meta_path = out / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != json.loads(json.dumps(meta)):
        raise SystemExit(f"{out} was generated with other settings, see {meta_path}")
    meta_path.write_text(json.dumps(meta, indent=2))
    oh._install_patches(True)  # inherited by the forked workers
    batches = range(args.start, args.start + args.num_batches)
    jobs = [(b, str(out), args.n_extra, args.chunk, args.seed) for b in batches]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for msg in pool.imap_unordered(_gen_batch, jobs):
            print(msg, flush=True)


# ---- check


def _corr(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """(Pearson, Spearman)."""
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(ra, rb)[0, 1])


def _quantiles(v: np.ndarray) -> str:
    qs = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return " ".join(f"{q:+.4f}" for q in qs)


def cmd_check(args: argparse.Namespace) -> None:
    """Labels from two independent halves of 2 x n_extra extra rows: split-half reliability, timing, and the bias on
    known nulls (row-permuted copies of real columns)."""
    oh._install_patches(True)
    oh._seed(args.seed)
    t0 = time.time()
    prior = oh.OracleGraphPrior(
        n_extra=2 * args.n_extra, chunk=args.chunk, config=oh._stage1_config(), device="cpu",
        **(oh.STAGE1_PRIOR | {"batch_size": args.n}),
    )  # fmt: skip
    _, _, d, _, _, rec_bytes = prior.get_batch()
    t_gen = time.time() - t0
    rng = np.random.default_rng(args.seed)
    va, vb, sa, sb, s_top, v_null, s_null = [], [], [], [], [], [], []
    t0 = time.time()
    for r in pickle.loads(rec_bytes):
        orc = r["_oracle"]
        x, y, k = orc["x_extra"].numpy(), orc["y_extra"].numpy(), orc["n_classes"]
        m = len(y) // 2
        a = value_labels(x[:m], y[:m], k, rng)
        b = value_labels(x[m:], y[m:], k, rng, pairs=a["pairs"])
        dd = x.shape[1]
        va.append(a["value"][:dd]), vb.append(b["value"][:dd])
        if len(a["pairs"]):
            i, j = a["pairs"].T
            sa.append(a["synergy"][i, j]), sb.append(b["synergy"][i, j])
            top = np.argsort(-a["value"][:dd])[: min(TOP_K, dd)]
            s_top.append(np.isin(i, top) & np.isin(j, top))
            # known nulls: row-permuted copies of real partner columns are independent of y and of every column, so
            # their C5 and their R3 with any column must be 0 (two low-C5 columns are no null: XOR)
            sel = a["pairs"][: N_NULL]
            xa = x[:m]
            copies = xa[rng.permutation(m)][:, sel[:, 1]]
            null_pairs = np.stack([sel[:, 0], dd + np.arange(len(sel))], axis=1)
            c = value_labels(np.concatenate([xa, copies], axis=1), y[:m], k, rng, pairs=null_pairs)
            v_null.append(c["value"][dd : dd + len(sel)])
            s_null.append(c["synergy"][null_pairs[:, 0], null_pairs[:, 1]])
    t_lab = time.time() - t0
    va, vb, sa, sb, s_top, v_null, s_null = map(np.concatenate, (va, vb, sa, sb, s_top, v_null, s_null))
    print(f"{args.n} datasets, mean d {d.float().mean():.1f}, {2 * args.n_extra} extra rows each: "
          f"generation {t_gen / args.n:.1f}s / dataset, labels {t_lab / (2 * args.n):.2f}s / dataset and half")
    print(f"C5  n={len(va)}  half A vs half B: Pearson {_corr(va, vb)[0]:.3f}, Spearman {_corr(va, vb)[1]:.3f}")
    print(f"    quantiles 5/25/50/75/95/99%: {_quantiles(va)};  share > 0.01 {np.mean(va > 0.01):.3f}, "
          f"> 0.05 {np.mean(va > 0.05):.3f}")
    print(f"R3  n={len(sa)}  half A vs half B: Pearson {_corr(sa, sb)[0]:.3f}, Spearman {_corr(sa, sb)[1]:.3f}; "
          f"top pairs {_corr(sa[s_top], sb[s_top])[0]:.3f}, random pairs {_corr(sa[~s_top], sb[~s_top])[0]:.3f} "
          f"(Pearson)")
    print(f"    quantiles 5/25/50/75/95/99%: {_quantiles(sa)}")
    big = np.abs(sa) > 0.01
    agree = np.mean(np.sign(sa[big]) == np.sign(sb[big]))
    print(f"    |R3| > 0.01: {big.mean():.3f} of pairs, sign agrees in half B for {agree:.3f}")
    print(f"known nulls (row-permuted copies, n={len(s_null)}): C5 mean {v_null.mean():+.5f} std {v_null.std():.5f}; "
          f"R3 mean {s_null.mean():+.5f} std {s_null.std():.5f}, |R3| > 0.01 {np.mean(np.abs(s_null) > 0.01):.3f}")


# ---- cli


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("gen", help="generate prior batches with value labels")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--num_batches", type=int, required=True)
    p.add_argument("--start", type=int, default=0, help="First batch index (existing batches are skipped)")
    p.add_argument("--n_extra", type=int, default=N_EXTRA)
    p.add_argument("--chunk", type=int, default=CHUNK)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--workers", type=int, default=64)
    p.set_defaults(func=cmd_gen)

    p = sub.add_parser("check", help="split-half reliability, null bias and timing on a few datasets")
    p.add_argument("--n", type=int, default=64, help="Datasets (a multiple of batch_size_per_gp = 16)")
    p.add_argument("--n_extra", type=int, default=N_EXTRA, help="Rows per half")
    p.add_argument("--chunk", type=int, default=CHUNK)
    p.add_argument("--seed", type=int, default=SEED - 1)
    p.set_defaults(func=cmd_check)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
