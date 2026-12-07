"""Oracle headroom of TabICL on the stage-1 graph_scm prior (docs/delevopment/scm_info_exploration.csv, rows 0-1 / 0-2).

How much of TabICL's cross-entropy on its own prior is reducible at all? A fresh synthetic val set is generated with
the stage-1 prior settings (scripts/gen_prior_clf_stage1_graphs.sh) and every dataset gets two oracles:

- **latent oracle** p(y | complete SCM state): exact. A neighbor converter on Y makes y a deterministic function of
  its node (one-hot). A softmax converter samples y; its softmax probabilities are the posterior unless the sample
  is passed on (softmax_int / softmax_disc write it back into the node), in which case Y's children see y itself
  and the complete state determines y again (one-hot). It conditions on latent dimensions no table model can see, so
  it is *not* a reachable ceiling; the part between it and the large-sample oracle is irreducible for any model that
  only sees the columns.
- **large-sample oracle** p(y | x_obs): ``N_EXTRA`` extra rows are drawn from the *same* fitted SCM and estimators are
  fitted on them. The primary oracle is the official TabICLv2 checkpoint with the 50k extra rows as context (clearly
  better than XGBoost in a pilot); XGBoost on GPU and the average of the two are sensitivity checks. Every
  estimator's expected CE is >= the Bayes CE, so the estimated headroom (model CE - oracle CE) is a lower bound of
  the true headroom. The 5k / 20k-context versions show how far the oracle still is from converging.

Re-sampling the same SCM is not possible with the generator as is: ``RandomNodeFunction._transform`` draws a new root
distribution (``RandomPoints.sample`` builds a new random function on every call), new per-dimension feature weights
and a new node scale on every call. ``_install_patches`` freezes these draws after the first call while consuming the
RNG exactly as the original code on the first call (``selftest`` checks that the first call reproduces the original
generator bit for bit and that the extra rows match the original rows' marginals). With ``ensure_iid=False`` (the
paper default) the fitted transforms (tree splits, discretization centers, standardization) were fitted on the
original rows, so those rows are slightly special relative to the extra rows; this is ignored.

Outputs (paths are module constants):
  prior/clf_stage1_oracle_val_gp16/batch_XXXXXX{.pt,_graphs.pkl,_oracle.pt}  standard prior format + oracle data
  results/oracle/fit/batch_XXXXXX.csv (+ _probs.pt)   large-sample / latent oracle CE per dataset
  results/oracle/eval__<name>.csv                    TabICL checkpoint CE per dataset (training forward)
  results/oracle/obs__<prior dir>.csv                observability / noise stratifiers from the graph records
  results/oracle/summary_*.csv                       stratified tables written by ``analyze``

Usage (on the server, in tmux):
  python scripts/oracle_headroom.py selftest
  python scripts/oracle_headroom.py gen --num_batches 50 --workers 50
  python scripts/oracle_headroom.py fit --part tabicl --gpus 0,1,2,3 --procs_per_gpu 2   # GPU
  python scripts/oracle_headroom.py fit --part xgb --cpu_procs 50 --threads 2            # CPU, concurrently
  python scripts/oracle_headroom.py latent
  python scripts/oracle_headroom.py eval --name base_s10000 --ckpt $BASE_CKPT --device cuda:0
  python scripts/oracle_headroom.py obs --prior_dir /data/yzk/tableicl/prior/clf_stage1_oracle_val_gp16
  python scripts/oracle_headroom.py obs --prior_dir /data/yzk/tableicl/prior/clf_stage1_test_gp16_graphs
  python scripts/oracle_headroom.py analyze --model base_s10000
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from tabicl.prior._dataset import GraphPrior, should_filter
from tabicl.prior._graph_scm import GraphSCM
from tabicl.prior._reg2cls import outlier_removing, standard_scaling, torch_nanstd
from tabicl.prior.graph_lib._base import Context, Dataset, DatasetProperties
from tabicl.prior.graph_lib._config import PriorConfig
from tabicl.prior.graph_lib._converter import CategoricalSoftmaxDiscretizer
from tabicl.prior.graph_lib._dataset import RandomDataset
from tabicl.prior.graph_lib._function import RandomFunction
from tabicl.prior.graph_lib._node_function import RandomNodeFunction
from tabicl.prior.graph_lib._points import (
    RandomCirclePoints,
    RandomCovariancePoints,
    RandomGaussianPoints,
    RandomUniformPoints,
)
from tabicl.prior.graph_lib._properties import sample_categorical_sizes
from tabicl.prior.graph_lib._weights import RandomWeights

DATA_ROOT = Path("/data/yzk/tableicl")
ORACLE_DIR = DATA_ROOT / "prior" / "clf_stage1_oracle_val_gp16"
TEST_DIR = DATA_ROOT / "prior" / "clf_stage1_test_gp16_graphs"
OFFICIAL_CKPT = DATA_ROOT / "checkpoints" / "official" / "tabicl-classifier-v2-20260212.ckpt"
RESULTS = Path("/data/yzk/tabicl/results/oracle")
EVAL_SYNTH = Path("/data/yzk/tabicl/results/eval_synth")  # per-dataset CE of the injection runs (inject branch)
MAX_CLASSES = 10
N_EXTRA = 50_000  # extra rows per dataset from the same SCM
SMALL_N, MID_N = 5_000, 20_000  # convergence check of the large-sample estimators
EPS = 1e-6  # probability floor before CE, so that a class the estimator never saw does not give inf

# Same prior settings as scripts/gen_prior_clf_stage1_graphs.sh (and train_v2_clf_stage1.sh)
STAGE1_PRIOR = dict(
    batch_size=64,
    batch_size_per_gp=16,
    min_features=1,
    max_features=100,
    max_classes=MAX_CLASSES,
    min_seq_len=None,
    max_seq_len=1024,
    log_seq_len=False,
    log_n_features=False,
    seq_len_per_gp=True,
    min_train_size=0.3,
    max_train_size=0.9,
    replay_small=False,
)
STAGE1_CONFIG_ARGS = [
    "--graph_noise", "False",
    "--filter_unpredictable_graphs", "True",
    "--filter_unpredictable_datasets", "True",
    "--allow_act_warping", "False",
    "--min_n_nodes", "2",
    "--max_n_nodes", "32",
    "--cauchy_dag_offset", "0.0",
]  # fmt: skip


def _stage1_config() -> PriorConfig:
    """PriorConfig exactly as ``python -m tabicl.prior`` builds it from the stage-1 command line."""
    parser = argparse.ArgumentParser()
    PriorConfig.add_args_to_parser(parser)
    return PriorConfig.from_args(parser.parse_args(STAGE1_CONFIG_ARGS))


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---- frozen re-sampling of a fitted SCM


def _root_points(node: RandomNodeFunction, cache: dict, n_samples: int) -> torch.Tensor:
    """``RandomPoints.sample`` with the base distribution and the random function frozen after the first call.

    The first call consumes the RNG in the same order as the original: choice of the base point type, construction of
    the random function, base points (for covariance points: matrix, inner choice, inner points), fit of the function.
    """
    n = node.n_features_
    if "root" not in cache:
        rp = node.random_points_
        base_cls = rp.sampler.choice(
            "random_base_points",
            [RandomUniformPoints, RandomCirclePoints, RandomGaussianPoints, RandomCovariancePoints],
        )
        fn = RandomFunction(rp.context, n, n)
        base = base_cls(rp.context)
        if isinstance(base, RandomCovariancePoints):
            matrix = torch.randn(n, n) * RandomWeights(base.context).sample(1, n)
            inner_cls = base.sampler.choice("random_covariance_base_points", [RandomUniformPoints, RandomGaussianPoints])
            inner_ctx = base.context

            def draw(m: int) -> torch.Tensor:
                return inner_cls(inner_ctx).sample(m, n) @ matrix.t()

        else:

            def draw(m: int) -> torch.Tensor:
                return base.sample(m, n)

        cache["root"] = (fn, draw)
    fn, draw = cache["root"]
    return fn(draw(n_samples))


def _node_transform_frozen(self: RandomNodeFunction, x: List[torch.Tensor], n_samples: int):
    """``RandomNodeFunction._transform`` with every per-call random draw frozen after the first call.

    The original draws the root distribution, the per-dimension feature weights, the node scale (and the noise level
    if enabled) anew on every call, so a second call would be a different SCM. Line by line identical otherwise.
    """
    cache = self.__dict__.setdefault("_frozen", {})
    if len(x) == 0:
        x = _root_points(self, cache, n_samples)
    else:
        x = self.random_func_(x)

    if self.config.use_node_feature_importance:
        x = self.std_(x)
        if "feat_w" not in cache:
            weights = self.random_weights_.sample(1, x.shape[1]).squeeze(0)
            cache["feat_w"] = weights / weights.square().mean().sqrt()
        x = x * cache["feat_w"][None, :]
    if self.config.use_node_l2_norm:
        x = self.l2_norm_(x)

    out_features = dict()
    start_idx = 0
    for name, converter in self.converters_.items():
        end_idx = start_idx + converter.get_n_features()
        assert end_idx <= self.n_features_
        tens, feat = converter(x[:, start_idx:end_idx])
        x[:, start_idx:end_idx] = tens
        out_features[name] = feat
        start_idx = end_idx

    if self.config.add_gaussian_noise:
        if "sigma" not in cache:
            cache["sigma"] = self.sampler.numerical("gaussian_noise_sigma", low=1e-5, high=1e0, use_log=True)
        x = x + cache["sigma"] * torch.randn_like(x)  # fresh noise on every call is part of the SCM

    if self.config.use_node_importance:
        if "scale" not in cache:
            cache["scale"] = self.sampler.numerical("node_importance", low=0.1, high=10.0, use_log=True)
        x = x * cache["scale"]

    return x, out_features


def _softmax_transform_recording(self: CategoricalSoftmaxDiscretizer, x: torch.Tensor):
    """``CategoricalSoftmaxDiscretizer._transform`` that also keeps the sampling probabilities (same RNG use)."""
    x = self.factor_ * self.standardize_(x) + self.bias_
    x[~torch.isfinite(x)] = 0.0
    probs = torch.softmax(x, dim=-1)
    self.last_probs_ = probs
    idxs = torch.multinomial(probs, num_samples=1, replacement=True).squeeze(-1)
    return self.embeddings_[idxs], idxs[:, None]


_ORIGINAL = {
    "node": RandomNodeFunction._transform,
    "softmax": CategoricalSoftmaxDiscretizer._transform,
}


def _install_patches(on: bool = True) -> None:
    """Process-wide patches (inherited by forked workers); ``on=False`` restores the original generator."""
    RandomNodeFunction._transform = _node_transform_frozen if on else _ORIGINAL["node"]
    CategoricalSoftmaxDiscretizer._transform = _softmax_transform_recording if on else _ORIGINAL["softmax"]


# ---- post-processing with the statistics of the original rows


def _postproc_stats(X_raw: torch.Tensor) -> Tuple[torch.Tensor, ...]:
    """Bounds of ``outlier_removing(threshold=4)`` and mean / std of the following ``standard_scaling``."""
    ddof = 1 if X_raw.shape[0] > 1 else 0
    mean = torch.nanmean(X_raw, dim=0)
    std = torch_nanstd(X_raw, dim=0, ddof=ddof).clip(min=1e-6)
    mask = (mean - 4 * std <= X_raw) & (X_raw <= mean + 4 * std) & ~torch.isnan(X_raw)
    masked = torch.where(mask, X_raw, torch.nan)
    m_mean = torch.nanmean(masked, dim=0)
    m_std = torch_nanstd(masked, dim=0, ddof=ddof).clip(min=1e-6)
    m_mean = torch.where(torch.isnan(m_mean), mean, m_mean)
    m_std = torch.where(torch.isnan(m_std), torch.zeros_like(std), m_std)
    lower = torch.nan_to_num(m_mean - 4 * m_std, nan=-torch.inf)
    upper = torch.nan_to_num(m_mean + 4 * m_std, nan=torch.inf)
    clamped = X_raw.clamp(min=lower, max=upper)
    s_mean = torch.nanmean(clamped, dim=0)
    s_std = torch_nanstd(clamped, dim=0, ddof=ddof).clip(min=1e-6)
    return lower, upper, s_mean, s_std


def _postproc_apply(X_raw: torch.Tensor, stats: Tuple[torch.Tensor, ...]) -> torch.Tensor:
    lower, upper, s_mean, s_std = stats
    return torch.clip((X_raw.clamp(min=lower, max=upper) - s_mean) / s_std, min=-100, max=100)


def _concat_x(data: Dict[str, torch.Tensor]) -> torch.Tensor:
    parts = [data[k] for k in ("x_cat", "x_num") if data.get(k) is not None]
    return torch.cat(parts, dim=-1).float()


# ---- generator with oracles


class OracleGraphSCM(GraphSCM):
    """``GraphSCM`` (classification) that keeps what is needed to compute the oracles of the accepted dataset.

    ``__call__`` repeats ``GraphSCM.__call__`` step by step (same RNG use) and always returns the graph record.
    ``compute_oracle`` is called only once the dataset passed the filters, because drawing the extra rows is the
    expensive part.
    """

    def __call__(self):
        assert not self.regression
        context = Context(config=self.config, device=self.device)
        properties = DatasetProperties(
            n_train=self.seq_len,
            n_test=0,
            cat_sizes={
                "x": sample_categorical_sizes(self.num_features, context, max_cat_size=200),
                "y": [self.num_classes],
            },
        )
        ds = RandomDataset(context).sample(properties)
        data = ds.get_concat_tensors()
        X_raw = _concat_x(data)

        X = outlier_removing(X_raw, threshold=4)
        X = standard_scaling(X)

        feat_perm = None
        if self.permute_features:
            feat_perm = torch.randperm(self.num_features, device=self.device)
            X = X[..., feat_perm]

        record = self._build_graph_record(ds, context, feat_perm)

        if self.num_features < self.max_features:
            X = F.pad(X, (0, self.max_features - self.num_features), mode="constant", value=0.0)

        y = data["y_cat"].view(-1)
        class_perm = torch.arange(self.num_classes, device=self.device)
        if self.permute_labels:
            class_perm = torch.randperm(self.num_classes, device=self.device)
            y = class_perm[y.long()]

        if torch.any(torch.isnan(X)) or torch.any(torch.isnan(y)):
            X = torch.zeros_like(X)
            y = torch.full_like(y, -100.0)

        self._state = dict(ds=ds, X_raw=X_raw, feat_perm=feat_perm, class_perm=class_perm, y_raw=data["y_cat"].view(-1))
        return X, y, record

    def _y_converter(self):
        ds = self._state["ds"]
        y_name = next(n for n, s in ds.feature_specs.items() if s.group == "y")
        y_node = next(i for i, specs in enumerate(ds.kwargs["node_feature_specs"]) if y_name in specs)
        return y_name, ds.kwargs["graph_func"].nodes_[y_node].converters_[y_name]

    def _y_sample_seen(self) -> bool:
        """Whether Y's sampled category is passed on to computed children (softmax_int / softmax_disc)."""
        ds = self._state["ds"]
        y_name, conv = self._y_converter()
        y_node = next(i for i, specs in enumerate(ds.kwargs["node_feature_specs"]) if y_name in specs)
        gf = ds.kwargs["graph_func"]
        has_child = any(y_node in gf.dag[i] and gf.should_compute_[i] for i in range(len(gf.dag)))
        return conv.mode in ("softmax_int", "softmax_disc") and has_child

    def _latent_probs(self, conv, y_raw: torch.Tensor) -> torch.Tensor:
        """p(y | complete SCM state) in the permuted label space, shape (n, num_classes).

        Softmax probabilities only if the sampled category stays hidden: with softmax_int / softmax_disc the sample
        is written back into Y's node and reaches its children, so the complete state determines y (one-hot).
        """
        if conv.mode.startswith("softmax") and not self._y_sample_seen():
            p = conv.disc.last_probs_.float()
        else:
            p = F.one_hot(y_raw.long(), self.num_classes).float()
        return p[:, torch.argsort(self._state["class_perm"])]

    @torch.no_grad()
    def compute_oracle(self, keep: torch.Tensor, n_extra: int, chunk: int) -> Dict[str, Any]:
        """Latent probabilities of the original rows and ``n_extra`` extra rows from the same SCM.

        Must be called right after ``__call__`` (the softmax converter of Y still holds the original rows'
        probabilities). The extra rows go through the same post-processing as the original rows, with the original
        rows' statistics, the same column permutation and the same deletion of constant columns.
        """
        st = self._state
        y_name, conv = self._y_converter()
        softmax = conv.mode.startswith("softmax") and not self._y_sample_seen()
        p_latent = self._latent_probs(conv, st["y_raw"])

        stats = _postproc_stats(st["X_raw"])
        graph_func = st["ds"].kwargs["graph_func"]
        xs, ys, ps = [], [], []
        for start in range(0, n_extra, chunk):
            m = min(chunk, n_extra - start)
            feats = graph_func(m)
            data = Dataset(tensors=feats, feature_specs=st["ds"].feature_specs).get_concat_tensors()
            x = _postproc_apply(_concat_x(data), stats)
            if st["feat_perm"] is not None:
                x = x[:, st["feat_perm"]]
            y_raw = data["y_cat"].view(-1)
            xs.append(x[:, keep])
            ys.append(st["class_perm"][y_raw.long()])
            ps.append(self._latent_probs(conv, y_raw))
        x_extra, y_extra, p_extra = torch.cat(xs), torch.cat(ys), torch.cat(ps)
        ok = torch.isfinite(x_extra).all(dim=1)
        return {
            "y_mode": conv.mode,
            "y_factor": float(conv.disc.factor_) if softmax else float("nan"),
            "n_classes": int(self.num_classes),
            "p_latent": p_latent,
            "x_extra": x_extra[ok].float(),
            "y_extra": y_extra[ok].to(torch.int8),
            # neighbor converters / seen softmax samples: one-hot of y_extra, not stored
            "p_extra": p_extra[ok].half() if softmax else None,
            "y_sample_seen": self._y_sample_seen(),
        }


class OracleGraphPrior(GraphPrior):
    """``GraphPrior`` whose datasets carry their oracle data in ``record["_oracle"]``."""

    def __init__(self, n_extra: int, chunk: int, **kwargs):
        super().__init__(record_graphs=True, n_jobs=1, **kwargs)
        self.n_extra = n_extra
        self.chunk = chunk

    @torch.no_grad()
    def generate_dataset(self, params: Dict[str, Any]):
        # same loop as GraphPrior.generate_dataset (classification, record_graphs=True), plus compute_oracle
        while True:
            scm = OracleGraphSCM(**params, return_graph_record=True)
            X, y, record = scm()
            X, y = X.unsqueeze(0), y.unsqueeze(0)
            d = torch.tensor([params["num_features"]], device=self.device, dtype=torch.long)
            keep = [len(torch.unique(X[0, :, j])) > 1 for j in range(params["num_features"])]

            X, d = self.delete_unique_features(X, d)
            if not (d > 0).all():
                continue
            ok, row_perm = _cls_sanity_check_perm(X, y, params["train_size"])
            if not ok:
                continue
            if should_filter(X[0], y[0], self.config, is_classif=True):
                continue

            final_idx = np.cumsum(keep) - 1
            for feat in record["features"].values():
                if "column_idx" in feat:
                    feat["kept"] = bool(keep[feat["column_idx"]])
                    feat["final_idx"] = int(final_idx[feat["column_idx"]]) if feat["kept"] else -1
            record["dataset"]["train_size"] = int(params["train_size"])
            record["dataset"]["d"] = int(d.item())
            record["_oracle"] = orc = scm.compute_oracle(torch.tensor(keep), self.n_extra, self.chunk)
            if row_perm is not None:  # the sanity check reordered the rows: keep p_latent aligned with them
                orc["p_latent"] = orc["p_latent"][row_perm]
            return X.squeeze(0), y.squeeze(0), d.squeeze(0), record


def _cls_sanity_check_perm(X: torch.Tensor, y: torch.Tensor, train_size: int, n_attempts: int = 10):
    """``Prior.cls_sanity_check`` for one dataset (same RNG use) that also returns the row permutation it applied.

    The original fixes an invalid split by permuting the rows of X and y in place, which would misalign anything
    computed per row before (here: the latent oracle). Returns (ok, permutation or None).
    """

    def valid(yi: torch.Tensor) -> bool:
        if train_size <= 0 or train_size >= yi.shape[0]:
            return False
        tr, te = set(torch.unique(yi[:train_size]).tolist()), set(torch.unique(yi[train_size:]).tolist())
        return tr == te and len(tr) >= 2

    if valid(y[0]):
        return True, None
    for _ in range(n_attempts):
        perm = torch.randperm(y.shape[1])
        if valid(y[0][perm]):
            X[0], y[0] = X[0][perm], y[0][perm]
            return True, perm
    return False, None


# ---- selftest


def _ks(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sample Kolmogorov-Smirnov statistic."""
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, grid, "right") / len(a) - np.searchsorted(b, grid, "right") / len(b)).max())


def cmd_selftest(args: argparse.Namespace) -> None:
    """(1) patched first call == original generator; (2) post-processing reproduces X; (3) extra rows ~ original."""
    config = _stage1_config()
    ks_frozen, ks_unfrozen = [], []
    for k in range(args.n):
        params = dict(seq_len=1000, num_features=20, max_features=100, num_classes=4, config=config, device="cpu")
        _install_patches(False)
        _seed(1000 + k)
        X_ref, y_ref = GraphSCM(**params)()
        _install_patches(True)
        _seed(1000 + k)
        scm = OracleGraphSCM(**params, return_graph_record=True)
        X, y, _ = scm()
        assert torch.equal(X_ref, X) and torch.equal(y_ref, y), "patched generator differs from the original"

        st = scm._state
        X_pp = _postproc_apply(st["X_raw"], _postproc_stats(st["X_raw"]))
        if st["feat_perm"] is not None:
            X_pp = X_pp[:, st["feat_perm"]]
        assert torch.allclose(X_pp, X[:, :20], atol=1e-5), "post-processing does not reproduce X"

        keep = torch.tensor([len(torch.unique(X[:, j])) > 1 for j in range(20)])
        orc = scm.compute_oracle(keep, n_extra=4000, chunk=2000)
        if args.unfrozen:  # contrast: original per-call draws -> a different SCM on every call
            _install_patches(False)
            unf = scm.compute_oracle(keep, n_extra=4000, chunk=2000)
            _install_patches(True)
        Xk = X[:, :20][:, keep].numpy()
        for j in range(Xk.shape[1]):
            if len(np.unique(Xk[:, j])) > 10:  # continuous columns only
                ks_frozen.append(_ks(Xk[:, j], orc["x_extra"][:, j].numpy()))
                if args.unfrozen:
                    ks_unfrozen.append(_ks(Xk[:, j], unf["x_extra"][:, j].numpy()))
        y_np = y.numpy()
        ll = np.log(orc["p_latent"][np.arange(len(y_np)), y_np].clamp(min=EPS).numpy()).mean()
        print(f"dataset {k}: mode {orc['y_mode']}, latent-oracle CE {-ll:.3f}, extra {tuple(orc['x_extra'].shape)}")
    print(f"generator identical on the first call: OK ({args.n} datasets); post-processing reproduces X: OK")
    print(f"KS(original rows, extra rows), median over columns: frozen {np.median(ks_frozen):.3f}", end="")
    print(f", unfrozen {np.median(ks_unfrozen):.3f}" if ks_unfrozen else "")
    print("(sampling noise for n=1000 vs 4000 is about 0.03-0.05)")


# ---- gen


def _gen_batch(job: Tuple[int, str, int, int, int]) -> str:
    batch_idx, out_dir, n_extra, chunk, seed = job
    out = Path(out_dir)
    batch_file = out / f"batch_{batch_idx:06d}.pt"
    if batch_file.exists():
        return f"{batch_idx}: exists"
    t0 = time.time()
    torch.set_num_threads(1)
    _seed(seed + batch_idx)
    prior = OracleGraphPrior(n_extra=n_extra, chunk=chunk, config=_stage1_config(), device="cpu", **STAGE1_PRIOR)
    X, y, d, seq_lens, train_sizes, rec_bytes = prior.get_batch()
    records = pickle.loads(rec_bytes)
    oracles = [r.pop("_oracle") for r in records]

    # oracle and graphs first, batch file last: a complete batch file means a complete batch
    torch.save(oracles, out / f"batch_{batch_idx:06d}_oracle.pt.tmp")
    (out / f"batch_{batch_idx:06d}_oracle.pt.tmp").replace(out / f"batch_{batch_idx:06d}_oracle.pt")
    (out / f"batch_{batch_idx:06d}_graphs.pkl.tmp").write_bytes(pickle.dumps(records))
    (out / f"batch_{batch_idx:06d}_graphs.pkl.tmp").replace(out / f"batch_{batch_idx:06d}_graphs.pkl")
    tmp = out / f"batch_{batch_idx:06d}.pt.tmp"
    torch.save(
        {"X": X, "y": y, "d": d, "seq_lens": seq_lens, "train_sizes": train_sizes, "batch_size": len(d)}, tmp
    )
    tmp.replace(batch_file)
    return f"{batch_idx}: {time.time() - t0:.0f}s"


def cmd_gen(args: argparse.Namespace) -> None:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(STAGE1_PRIOR, prior_type="graph_scm", regression=False, save_graphs=True, graph_noise=False,
                n_extra=args.n_extra, seed=args.seed, prior_config=_stage1_config().__dict__,
                note="oracle val set, scripts/oracle_headroom.py")  # fmt: skip
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    _install_patches(True)  # inherited by the forked workers
    jobs = [(b, str(out), args.n_extra, args.chunk, args.seed) for b in range(args.num_batches)]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for msg in pool.imap_unordered(_gen_batch, jobs):
            print(msg, flush=True)


# ---- fit (large-sample oracles)


def _probs_full(p: np.ndarray, classes: np.ndarray, n: int) -> np.ndarray:
    """Spread (n, len(classes)) probabilities over MAX_CLASSES columns, floor at EPS and renormalize."""
    full = np.zeros((n, MAX_CLASSES), dtype=np.float64)
    full[:, classes] = p
    full = np.maximum(full, EPS)
    return full / full.sum(1, keepdims=True)


def _ce_acc(p: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    return float(-np.log(p[np.arange(len(y)), y]).mean()), float((p.argmax(1) == y).mean())


def _fit_xgb(x: np.ndarray, y: np.ndarray, x_te: np.ndarray, device: str, seed: int, threads: int = 1) -> np.ndarray:
    import xgboost as xgb

    rng = np.random.default_rng(seed)
    val = rng.random(len(x)) < 0.1
    # encode on the fit part only: a very rare class may be missing there (it then gets the EPS floor)
    classes = np.unique(y[~val])
    if len(classes) == 1:
        return _probs_full(np.ones((len(x_te), 1)), classes, len(x_te))
    fit = ~val
    val &= np.isin(y, classes)
    y_enc = np.searchsorted(classes, y)
    clf = xgb.XGBClassifier(
        n_estimators=3000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        device=device,
        n_jobs=threads,
        early_stopping_rounds=50,
        eval_metric="mlogloss" if len(classes) > 2 else "logloss",  # binary objective has num_class = 1
        random_state=seed,
    )
    clf.fit(x[fit], y_enc[fit], eval_set=[(x[val], y_enc[val])], verbose=False)
    return _probs_full(clf.predict_proba(x_te), classes, len(x_te))


def _fit_tabicl(clf, x: np.ndarray, y: np.ndarray, x_te: np.ndarray) -> np.ndarray:
    clf.fit(x, y)
    return _probs_full(clf.predict_proba(x_te), clf.classes_.astype(np.int64), len(x_te))


def _fit_worker(job: Tuple[List[int], str, str, int, str, int]) -> None:
    """One process: the TabICL part (GPU: latent oracle, TabICL oracles, official model with the own context) or the
    XGBoost part (CPU, ``threads`` threads) of every dataset of ``files``."""
    files, device, prior_dir, n_ctx, part, threads = job
    out_dir = RESULTS / ("fit" if part == "tabicl" else "fit_xgb")
    if part == "tabicl":
        from tabicl import TabICLClassifier

        clf = TabICLClassifier(
            model_path=str(OFFICIAL_CKPT), allow_auto_download=False, device=device, n_estimators=4, random_state=0
        )
    else:
        torch.set_num_threads(threads)
    for f in files:
        out = out_dir / f"batch_{f:06d}.csv"
        if out.exists():
            continue
        t0 = time.time()
        batch = torch.load(Path(prior_dir) / f"batch_{f:06d}.pt", map_location="cpu", weights_only=True)
        oracles = torch.load(Path(prior_dir) / f"batch_{f:06d}_oracle.pt", map_location="cpu", weights_only=False)
        records = pickle.loads((Path(prior_dir) / f"batch_{f:06d}_graphs.pkl").read_bytes())
        X_all, y_all = batch["X"].unbind(), batch["y"].unbind()  # nested tensors (seq_len_per_gp)
        rows, probs = [], []
        for i, orc in enumerate(oracles):
            d, ts = int(batch["d"][i]), int(batch["train_sizes"][i])
            X, y = X_all[i][:, :d].numpy(), y_all[i].long().numpy()
            x_tr, y_tr, x_te, y_te = X[:ts], y[:ts], X[ts:], y[ts:]
            xe, ye = orc["x_extra"].numpy(), orc["y_extra"].long().numpy()
            # batches generated before the y_sample_seen fix stored softmax probabilities also when Y's sample
            # reaches its children; the posterior given the complete SCM state is then one-hot
            seen = bool(record_stats(records[i])["y_sample_seen"])
            p_lat = np.eye(MAX_CLASSES)[y_te] if seen else orc["p_latent"][ts:].numpy()
            if part == "tabicl":
                p = {
                    "latent": _probs_full(p_lat, np.arange(p_lat.shape[1]), len(y_te)),
                    "tabicl": _fit_tabicl(clf, xe[:n_ctx], ye[:n_ctx], x_te),
                    "tabicl_20k": _fit_tabicl(clf, xe[:MID_N], ye[:MID_N], x_te),
                    "tabicl_5k": _fit_tabicl(clf, xe[:SMALL_N], ye[:SMALL_N], x_te),
                    # reference: the official model with the dataset's own (small) context, no extra rows
                    "official_ctx": _fit_tabicl(clf, x_tr, y_tr, x_te),
                }
            else:
                p = {"xgb": _fit_xgb(xe, ye, x_te, device, seed=f * 100 + i, threads=threads)}
            row = {
                "file": f,
                "idx": i,
                "d": d,
                "n_classes": int(y.max()) + 1,
                "train_size": ts,
                "test_size": len(y_te),
                "n_extra": len(ye),
                "y_mode": orc["y_mode"],
                "y_factor": orc["y_factor"],
                "y_sample_seen": int(seen),
            }
            for k, v in p.items():
                row[f"ce_{k}"], row[f"acc_{k}"] = _ce_acc(v, y_te)
            rows.append(row)
            probs.append({k: torch.from_numpy(v).half() for k, v in p.items() if k in ("xgb", "tabicl", "latent")})
        torch.save(probs, out_dir / f"batch_{f:06d}_probs.pt")
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{device}: file {f} done in {time.time() - t0:.0f}s", flush=True)


def cmd_fit(args: argparse.Namespace) -> None:
    out_dir = RESULTS / ("fit" if args.part == "tabicl" else "fit_xgb")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_files = len(list(Path(args.prior_dir).glob("batch_??????.pt")))
    files = list(range(n_files if args.max_files is None else min(n_files, args.max_files)))
    if args.part == "tabicl":
        slots = [f"cuda:{g}" for g in args.gpus.split(",") for _ in range(args.procs_per_gpu)]
    else:
        slots = ["cpu"] * args.cpu_procs
    jobs = [(files[k :: len(slots)], dev, args.prior_dir, args.n_ctx, args.part, args.threads) for k, dev in enumerate(slots)]
    with mp.get_context("spawn").Pool(len(slots)) as pool:
        pool.map(_fit_worker, jobs)
    res = pd.concat(pd.read_csv(p) for p in sorted(out_dir.glob("batch_*.csv")))
    print(res.filter(like="ce_").mean().to_string(float_format=lambda v: f"{v:.4f}"))


# ---- latent (expected CE of the latent oracle, independent of row order)


def cmd_latent(args: argparse.Namespace) -> None:
    """Expected CE of the latent oracle, E[H(pi)] = mean entropy of p(y | complete state) over all rows.

    The Bayes CE of the latent oracle is the expected entropy of its posterior, which needs no alignment with the
    saved labels; batches generated before the ``_cls_sanity_check_perm`` fix have p_latent in the pre-sanity-check
    row order for the datasets whose rows were reordered (``row_perm_detected`` flags those with a one-hot p_latent).
    """
    rows = []
    for path in sorted(Path(args.prior_dir).glob("batch_??????_oracle.pt")):
        f = int(path.stem.split("_")[1])
        if args.max_files is not None and f >= args.max_files:
            continue
        oracles = torch.load(path, map_location="cpu", weights_only=False)
        records = pickle.loads((Path(args.prior_dir) / f"batch_{f:06d}_graphs.pkl").read_bytes())
        batch = torch.load(Path(args.prior_dir) / f"batch_{f:06d}.pt", map_location="cpu", weights_only=True)
        y_all = batch["y"].unbind()
        for i, orc in enumerate(oracles):
            p = orc["p_latent"].double().clamp(min=EPS)
            p = p / p.sum(1, keepdim=True)
            seen = bool(record_stats(records[i])["y_sample_seen"])
            one_hot = seen or not orc["y_mode"].startswith("softmax")
            ent = 0.0 if one_hot else float(-(p * p.log()).sum(1).mean())
            # detectable only where the stored p_latent is one-hot (neighbor converters)
            neighbor = orc["y_mode"].startswith("neighbor")
            mismatch = bool((orc["p_latent"].argmax(1) != y_all[i].long()).any()) if neighbor else False
            rows.append({"file": f, "idx": i, "ce_latent_exp": ent, "row_perm_detected": int(mismatch)})
    out = RESULTS / "latent.csv"
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    print(f"{len(res)} datasets, mean expected latent CE {res.ce_latent_exp.mean():.4f}, "
          f"rows reordered by the sanity check (detectable): {res.row_perm_detected.sum()} -> {out}")  # fmt: skip


# ---- eval (TabICL checkpoint, training forward as in training)


@torch.no_grad()
def cmd_eval(args: argparse.Namespace) -> None:
    from tabicl._model.tabicl import TabICL

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model = TabICL(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    assert ckpt["config"].get("dropout", 0.0) == 0, "the training forward is used for evaluation, needs dropout = 0"
    model = model.to(args.device).train()

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"eval__{args.name}.csv"
    rows = []
    for path in sorted(Path(args.prior_dir).glob("batch_??????.pt")):
        f = int(path.stem.split("_")[1])
        batch = torch.load(path, map_location="cpu", weights_only=True)
        d, seq_lens, train_sizes = batch["d"], batch["seq_lens"], batch["train_sizes"]
        X_all, y_all = batch["X"].unbind(), batch["y"].unbind()  # nested tensors (seq_len_per_gp)
        for s in range(0, len(d), args.micro):
            idx = list(range(s, min(s + args.micro, len(d))))
            assert len(seq_lens[idx].unique()) == 1 and len(train_sizes[idx].unique()) == 1, "micro crosses groups"
            ts, H = int(train_sizes[s]), int(d[idx].max())
            mx = torch.stack([X_all[i][:, :H] for i in idx]).to(args.device)
            my = torch.stack([y_all[i] for i in idx]).to(args.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                # d=None as in training (v2 default --ignore_d True; same as eval_synth on the inject branch)
                logits = model(mx, my[:, :ts], None).float()  # (B, test_size, MAX_CLASSES)
            y_te = my[:, ts:].long()
            ce = F.cross_entropy(logits.transpose(1, 2), y_te, reduction="none").mean(1)
            acc = (logits.argmax(-1) == y_te).float().mean(1)
            for b, i in enumerate(idx):
                rows.append({"file": f, "idx": i, "ce": ce[b].item(), "acc": acc[b].item()})
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    print(f"{args.name}: {len(res)} datasets, ce {res.ce.mean():.4f}, acc {res.acc.mean():.4f} -> {out}")


# ---- obs (stratifiers from graph records)


def _ancestors(parents: List[List[int]], node: int) -> set:
    seen, stack = set(), list(parents[node])
    while stack:
        a = stack.pop()
        if a not in seen:
            seen.add(a)
            stack.extend(parents[a])
    return seen


def _depth(parents: List[List[int]], node: int, memo: dict) -> int:
    if node not in memo:
        memo[node] = 0 if not parents[node] else 1 + max(_depth(parents, p, memo) for p in parents[node])
    return memo[node]


def record_stats(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Observability and noise stratifiers of one dataset (analysis only: none of them is identifiable)."""
    nodes = rec["nodes"]
    parents = [list(n["parents"]) for n in nodes]
    feats = rec["features"]
    y_name = next(k for k, v in feats.items() if v["group"] == "y")
    y_node = feats[y_name]["node"]
    kept = np.zeros(len(nodes), dtype=np.int64)  # kept x columns per node
    for v in feats.values():
        if v["group"] == "x" and v.get("kept", False):
            kept[v["node"]] += 1
    width = np.array([n.get("width", 0) for n in nodes], dtype=np.float64)
    anc = sorted(_ancestors(parents, y_node))
    roots = [a for a in anc if not parents[a]]
    anc_all = set(anc) | {y_node}

    def obs_frac(group: List[int]) -> float:
        w = width[group].sum() if group else 0.0
        return float(np.minimum(kept[group], width[group]).sum() / w) if w > 0 else float("nan")

    y_conv = next(c for c in nodes[y_node]["converters"] if c["feature"] == y_name)
    y_has_child = any(y_node in n["parents"] and n.get("computed", False) for n in nodes)
    # softmax_disc / softmax_int pass the *sampled* category on to the children: noise upstream of Y
    noisy_up = sum(
        c.get("mode") in ("softmax_disc", "softmax_int") for a in anc for c in nodes[a].get("converters", [])
    )
    # a column is related to Y if its node and Y's node share an ancestor (or one is an ancestor of the other)
    related = 0
    for v in feats.values():
        if v["group"] == "x" and v.get("kept", False):
            if (_ancestors(parents, v["node"]) | {v["node"]}) & anc_all:
                related += 1
    d = int(kept.sum())
    return {
        "y_mode": y_conv["mode"],
        "y_factor": (y_conv.get("disc") or {}).get("factor") or float("nan"),
        "n_nodes": len(nodes),
        "n_anc": len(anc),
        "y_depth": _depth(parents, y_node, {}),
        "y_is_root": int(not parents[y_node]),
        # the sampled category of a softmax_int / softmax_disc Y reaches Y's children, so columns can observe y
        "y_sample_seen": int(y_conv["mode"] in ("softmax_int", "softmax_disc") and y_has_child),
        "y_has_child": int(y_has_child),
        "n_hosts": int((kept > 0).sum() + (kept[y_node] == 0)),
        "y_same": int(kept[y_node]),
        "par_obs_frac": float(np.mean([kept[p] > 0 for p in parents[y_node]])) if parents[y_node] else float("nan"),
        "anc_obs_frac": obs_frac(anc),
        "root_obs_frac": obs_frac(roots),
        "noisy_up": int(noisy_up),
        "frac_related": related / d if d else float("nan"),
    }


def cmd_obs(args: argparse.Namespace) -> None:
    prior_dir = Path(args.prior_dir)
    rows = []
    for path in sorted(prior_dir.glob("batch_??????_graphs.pkl")):
        f = int(path.stem.split("_")[1])
        for i, rec in enumerate(pickle.loads(path.read_bytes())):
            rows.append({"file": f, "idx": i, **record_stats(rec)})
    out = RESULTS / f"obs__{prior_dir.name}.csv"
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} datasets -> {out}")


# ---- analyze


def _bins(s: pd.Series, edges: List[float], fmt: str = "{:g}") -> pd.Series:
    labels = [f"[{fmt.format(a)}, {fmt.format(b)})" for a, b in zip(edges[:-1], edges[1:])]
    return pd.cut(s, edges, right=False, labels=labels)


def _strata(df: pd.DataFrame) -> Dict[str, pd.Series]:
    return {
        "y_mode": df.y_mode.str.split("_").str[0],  # softmax / neighbor
        "y_factor": _bins(df.y_factor, [0, 0.3, 1, 3, 11]),
        "d": _bins(df.d, [1, 11, 21, 41, 71, 101]),
        "train_size": _bins(df.train_size, [0, 200, 400, 600, 1024]),
        "n_classes": _bins(df.n_classes, [2, 3, 5, 8, 11]),
        "y_same": (df.y_same > 0).map({True: "Y node hosts x", False: "no x on Y node"}),
        "y_is_root": df.y_is_root.map({1: "Y is a root", 0: "Y has parents"}),
        "y_sample_seen": df.y_sample_seen.map({1: "Y's sample reaches children", 0: "hidden / deterministic"}),
        "par_obs_frac": _bins(df.par_obs_frac, [0, 0.01, 0.5, 0.99, 1.01], "{:.2f}"),
        "anc_obs_frac": _bins(df.anc_obs_frac, [0, 0.05, 0.1, 0.2, 0.4, 1.01], "{:.2f}"),
        "root_obs_frac": _bins(df.root_obs_frac, [0, 0.05, 0.1, 0.2, 0.4, 1.01], "{:.2f}"),
        "noisy_up": _bins(df.noisy_up, [0, 1, 2, 4, 100]),
        "frac_related": _bins(df.frac_related, [0, 0.5, 0.8, 0.99, 1.01], "{:.2f}"),
    }


def _table(df: pd.DataFrame, by: pd.Series, cols: Dict[str, str]) -> pd.DataFrame:
    g = df.groupby(by, observed=True)
    t = pd.DataFrame({"n": g.size(), **{name: g[c].mean() for name, c in cols.items()}})
    return t


def cmd_analyze(args: argparse.Namespace) -> None:
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    out_lines: List[str] = []

    def show(title: str, t: pd.DataFrame, csv_name: Optional[str] = None) -> None:
        text = f"\n## {title}\n{t.to_string(float_format=fmt)}"
        print(text)
        out_lines.append(text)
        if csv_name:
            t.to_csv(RESULTS / f"summary_{csv_name}.csv")

    fit_files = sorted((RESULTS / "fit").glob("batch_*.csv"))
    if fit_files:
        _analyze_oracle(args, fit_files, show)
    _analyze_test_gain(show)
    (RESULTS / "summary.txt").write_text("\n".join(out_lines))


def _analyze_oracle(args: argparse.Namespace, fit_files: List[Path], show) -> None:
    # -- 0-1: headroom on the oracle val set
    fit = pd.concat(pd.read_csv(p) for p in fit_files)
    obs = pd.read_csv(RESULTS / f"obs__{Path(args.prior_dir).name}.csv")
    df = fit.merge(obs.drop(columns=["y_mode", "y_factor", "y_sample_seen"]), on=["file", "idx"])
    for m in args.model:
        ev = pd.read_csv(RESULTS / f"eval__{m}.csv").rename(columns={"ce": f"ce_{m}", "acc": f"acc_{m}"})
        df = df.merge(ev, on=["file", "idx"])
    if (RESULTS / "latent.csv").exists():  # alignment-free expected CE of the latent oracle (see cmd_latent)
        lat = pd.read_csv(RESULTS / "latent.csv")
        df = df.merge(lat, on=["file", "idx"])
        df["ce_latent"] = df["ce_latent_exp"]
    xgb_files = sorted((RESULTS / "fit_xgb").glob("batch_*.csv"))
    if xgb_files:
        xgb = pd.concat(pd.read_csv(p) for p in xgb_files)[["file", "idx", "ce_xgb", "acc_xgb"]]
        df = df.merge(xgb, on=["file", "idx"])
    # primary oracle: TabICLv2 with 50k context rows (pre-specified, no selection); the per-dataset minimum over the
    # estimators is a sensitivity check (slightly optimistic: chosen on the same test rows)
    est = ["tabicl", "xgb"] if xgb_files else ["tabicl"]
    df["ce_oracle"] = df["ce_tabicl"]
    df["ce_oracle_min"] = df[[f"ce_{e}" for e in est]].min(1)
    m0 = args.model[0]
    df["gap"] = df[f"ce_{m0}"] - df["ce_oracle"]
    df["gap_min"] = df[f"ce_{m0}"] - df["ce_oracle_min"]
    df["gap_official"] = df["ce_official_ctx"] - df["ce_oracle"]
    df["hidden"] = df["ce_oracle"] - df["ce_latent"]  # irreducible part caused by unobserved latent dims

    overall = {f"ce_{m}": df[f"ce_{m}"].mean() for m in args.model}
    overall.update({c: df[c].mean() for c in df.columns if c.startswith("ce_") and c not in overall})
    show(f"0-1 overall means over {len(df)} datasets (CE)", pd.Series(overall).to_frame("mean"), "overall")
    rel = pd.Series(
        {
            "gap (model - oracle)": df.gap.mean(),
            "gap / model CE": df.gap.mean() / df[f"ce_{m0}"].mean(),
            "gap_min (model - best estimator)": df.gap_min.mean(),
            "gap_min / model CE": df.gap_min.mean() / df[f"ce_{m0}"].mean(),
            "official ctx - oracle": df.gap_official.mean(),
            "oracle - latent oracle (hidden)": df.hidden.mean(),
            "tabicl_20k - tabicl_50k (oracle still improving)": (df.ce_tabicl_20k - df.ce_tabicl).mean(),
            "tabicl_5k - tabicl_50k": (df.ce_tabicl_5k - df.ce_tabicl).mean(),
            "share of datasets with gap < 0.01": (df.gap < 0.01).mean(),
            "share of datasets with gap < 0": (df.gap < 0).mean(),
            "share of total gap from top 10% datasets": df.gap.clip(lower=0).nlargest(len(df) // 10).sum()
            / df.gap.clip(lower=0).sum(),
        }
    )
    show("0-1 headroom", rel.to_frame("value"), "headroom")
    cols = {f"ce_{m0}": f"ce_{m0}", "ce_official_ctx": "ce_official_ctx", "ce_oracle": "ce_oracle",
            "ce_latent": "ce_latent", "gap": "gap", "gap_rel": "gap_rel", "hidden": "hidden"}  # fmt: skip
    df["gap_rel"] = df.gap / df[f"ce_{m0}"].clip(lower=1e-3)
    for name, by in _strata(df).items():
        show(f"0-1 / 0-2 by {name}", _table(df, by, cols), f"oracle_by_{name}")
    df.to_csv(RESULTS / "merged_oracle.csv", index=False)


def _analyze_test_gain(show) -> None:
    # -- 0-2 on the existing test set: where did the injection gains land?
    obs_test = RESULTS / f"obs__{TEST_DIR.name}.csv"
    if obs_test.exists() and (EVAL_SYNTH / "test__v2_base_s3000.csv").exists():
        t = pd.read_csv(obs_test)
        base = pd.read_csv(EVAL_SYNTH / "test__v2_base_s3000.csv")[["file", "idx", "d", "n_classes", "train_size", "ce"]]
        t = t.merge(base, on=["file", "idx"])
        runs = {"gnn": "test__v2_inject_s3000.csv", "labels": "test__v2_labels_inject_s3000.csv",
                "shuffle": "test__v2_shuffle_s3000.csv"}  # fmt: skip
        gcols = {"ce_base": "ce"}
        for k, fname in runs.items():
            if (EVAL_SYNTH / fname).exists():
                r = pd.read_csv(EVAL_SYNTH / fname)[["file", "idx", "ce"]].rename(columns={"ce": f"ce_{k}"})
                t = t.merge(r, on=["file", "idx"])
                t[f"gain_{k}"] = t[f"ce_{k}"] - t.ce
                gcols[f"gain_{k}"] = f"gain_{k}"
        for name, by in _strata(t).items():
            tab = _table(t, by, gcols)
            for k in [c for c in gcols if c.startswith("gain")]:
                tab[f"rel_{k}"] = tab[k] / tab["ce_base"]  # relative CE change of the stratum
            show(f"0-2 test set ({len(t)} datasets): injection gain (CE inject - base) by {name}",
                 tab, f"test_gain_by_{name}")  # fmt: skip
        num = ["d", "train_size", "n_classes", "y_factor", "y_same", "par_obs_frac", "anc_obs_frac", "root_obs_frac",
               "noisy_up", "frac_related", "n_anc", "y_depth", "y_is_root", "ce"]  # fmt: skip
        corr = pd.DataFrame(
            {k: [t[c].corr(t[k], method="spearman") for c in num] for k in gcols if k.startswith("gain")}, index=num
        )
        show("0-2 test set: Spearman correlation of injection gain with stratifiers", corr, "test_gain_corr")
        t.to_csv(RESULTS / "merged_test_gain.csv", index=False)


# ---- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selftest")
    s.add_argument("--n", type=int, default=6)
    s.add_argument("--unfrozen", type=lambda v: v.lower() == "true", default=True)
    g = sub.add_parser("gen")
    g.add_argument("--out_dir", default=str(ORACLE_DIR))
    g.add_argument("--num_batches", type=int, default=50)
    g.add_argument("--workers", type=int, default=50)
    g.add_argument("--n_extra", type=int, default=N_EXTRA)
    g.add_argument("--chunk", type=int, default=5000)
    g.add_argument("--seed", type=int, default=20261207)
    f = sub.add_parser("fit")
    f.add_argument("--prior_dir", default=str(ORACLE_DIR))
    f.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    f.add_argument("--procs_per_gpu", type=int, default=2)
    f.add_argument("--part", choices=["tabicl", "xgb"], default="tabicl", help="GPU TabICL part or CPU XGBoost part")
    f.add_argument("--cpu_procs", type=int, default=50, help="processes of the xgb part")
    f.add_argument("--threads", type=int, default=2, help="threads per process of the xgb part")
    f.add_argument("--n_ctx", type=int, default=N_EXTRA, help="context rows of the TabICL large-sample oracle")
    f.add_argument("--max_files", type=int, default=None)
    e = sub.add_parser("eval")
    e.add_argument("--prior_dir", default=str(ORACLE_DIR))
    e.add_argument("--name", required=True)
    e.add_argument("--ckpt", required=True)
    e.add_argument("--device", default="cuda:0")
    e.add_argument("--micro", type=int, default=16, help="datasets per forward; must divide batch_size_per_gp")
    e.add_argument("--amp", type=lambda v: v.lower() == "true", default=True)
    lt = sub.add_parser("latent")
    lt.add_argument("--prior_dir", default=str(ORACLE_DIR))
    lt.add_argument("--max_files", type=int, default=None)
    o = sub.add_parser("obs")
    o.add_argument("--prior_dir", default=str(ORACLE_DIR))
    a = sub.add_parser("analyze")
    a.add_argument("--prior_dir", default=str(ORACLE_DIR))
    a.add_argument("--model", nargs="+", default=["base_s10000"], help="eval names; the first is the reference")
    args = p.parse_args()
    {"selftest": cmd_selftest, "gen": cmd_gen, "fit": cmd_fit, "latent": cmd_latent, "eval": cmd_eval,
     "obs": cmd_obs, "analyze": cmd_analyze}[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    main()
