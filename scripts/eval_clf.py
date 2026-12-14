"""Evaluate TabICL classifier checkpoints on real-world benchmarks.

Suites (data under /data/yzk/tableicl/benchmark):
  val       55 TabPFNv2 dev datasets (overlaps removed). Protocol follows the TabICLv2 ablations:
            train = min(2048, 2/3 n) rows, the rest is test; 2 random stratified splits.
  tabarena  38 TabArena-v0.1 classification datasets with official splits (repeat 0, folds 0-2 by default).
  talent    161 TALENT classification datasets with official train/test splits (val split unused).

Every split is generated from a fixed seed that depends only on (dataset, split), so all checkpoints
see exactly the same train/test rows. Results are appended per split to a CSV, so a run can be resumed.

Usage:
  # evaluate one checkpoint (one GPU per process; run several models in parallel on different GPUs)
  python scripts/eval_clf.py run --suite val --name ours_10k \
      --ckpt /data/yzk/tableicl/checkpoints/tabiclv2-clf/stage1/step-10000.ckpt --device cuda:0
  # compare all models evaluated on a suite
  python scripts/eval_clf.py summary --suite val
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
import warnings
import zlib

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

BENCH = "/data/yzk/tableicl/benchmark"
RESULTS = "/data/yzk/tabicl/results/eval"
TARGET = "__target__"


# ----------------------------------------------------------------------------- data
def _seed(*keys) -> int:
    return zlib.crc32("|".join(map(str, keys)).encode()) % (2**31)


def _subsample(idx: np.ndarray, y: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Deterministic (stratified when possible) subsample of `idx` to at most n rows."""
    if n is None or len(idx) <= n:
        return idx
    try:
        keep, _ = train_test_split(idx, train_size=n, stratify=y[idx], random_state=seed)
    except ValueError:  # a class with a single member
        keep, _ = train_test_split(idx, train_size=n, random_state=seed)
    return np.sort(keep)


def _split(n: int, y: np.ndarray, n_train: int, seed: int):
    idx = np.arange(n)
    try:
        tr, te = train_test_split(idx, train_size=n_train, stratify=y, random_state=seed)
    except ValueError:
        tr, te = train_test_split(idx, train_size=n_train, random_state=seed)
    return np.sort(tr), np.sort(te)


def iter_val(args):
    meta = pd.read_csv(f"{BENCH}/splits/val_clf.csv")
    files = {int(f.split("_")[0]): f for f in os.listdir(f"{BENCH}/val_tabpfn_clf") if f[0].isdigit()}
    for _, r in meta.iterrows():
        df = pd.read_parquet(f"{BENCH}/val_tabpfn_clf/{files[r.openml_did]}")
        X, y = df.drop(columns=[TARGET]), df[TARGET].astype(str).to_numpy()
        n_train = min(args.max_train or 2048, int(round(len(df) * 2 / 3)))
        for s in range(args.n_splits):
            seed = _seed(r["name"], s)
            tr, te = _split(len(df), y, n_train, seed)
            te = _subsample(te, y, args.max_test, seed)
            yield r["name"], s, X.iloc[tr], y[tr], X.iloc[te], y[te]


def iter_tabarena(args):
    meta = pd.read_csv(f"{BENCH}/splits/tabarena_clf.csv")
    for _, r in meta.iterrows():
        stem = f"{BENCH}/tabarena/{r.did}_{r['name']}"
        df = pd.read_parquet(f"{stem}.parquet")
        X, y = df.drop(columns=[TARGET]), df[TARGET].astype(str).to_numpy()
        splits = json.load(open(f"{stem}_splits.json"))["splits"]
        splits = [sp for sp in splits if sp["repeat"] < args.tabarena_repeats]
        for sp in splits:
            s = f"r{sp['repeat']}f{sp['fold']}"
            seed = _seed(r["name"], s)
            tr = _subsample(np.asarray(sp["train"]), y, args.max_train, seed)
            te = _subsample(np.asarray(sp["test"]), y, args.max_test, seed + 1)
            yield r["name"], s, X.iloc[tr], y[tr], X.iloc[te], y[te]


def _load_talent(folder: str, part: str):
    d = f"{BENCH}/talent/data/{folder}"
    parts = []
    if os.path.exists(f"{d}/N_{part}.npy"):
        N = np.load(f"{d}/N_{part}.npy", allow_pickle=True).astype(float)
        parts.append(pd.DataFrame(N, columns=[f"n{i}" for i in range(N.shape[1])]))
    if os.path.exists(f"{d}/C_{part}.npy"):
        C = np.load(f"{d}/C_{part}.npy", allow_pickle=True)
        parts.append(pd.DataFrame(C, columns=[f"c{i}" for i in range(C.shape[1])]).astype(str).astype("category"))
    X = pd.concat(parts, axis=1)
    y = np.load(f"{d}/y_{part}.npy", allow_pickle=True).astype(str)
    return X, y


def iter_talent(args):
    meta = pd.read_csv(f"{BENCH}/splits/talent_clf.csv")
    for _, r in meta.iterrows():
        Xtr, ytr = _load_talent(r.folder, "train")
        Xte, yte = _load_talent(r.folder, "test")
        name = r.folder  # the name column is empty for 63 TALENT datasets (read as NaN)
        seed = _seed(name, 0)
        tr = _subsample(np.arange(len(ytr)), ytr, args.max_train, seed)
        te = _subsample(np.arange(len(yte)), yte, args.max_test, seed + 1)
        yield name, 0, Xtr.iloc[tr], ytr[tr], Xte.iloc[te], yte[te]


SUITES = {"val": iter_val, "tabarena": iter_tabarena, "talent": iter_talent}
DEFAULTS = {  # (max_train, max_test)
    "val": (2048, 10000),
    "tabarena": (10000, 10000),
    "talent": (10000, 10000),
}


# ----------------------------------------------------------------------------- metrics
def metrics(y_true: np.ndarray, classes: np.ndarray, proba: np.ndarray, all_classes: np.ndarray) -> dict:
    # map model output onto all classes of the dataset (classes absent in train get prob 0)
    P = np.zeros((len(y_true), len(all_classes)))
    pos = np.searchsorted(all_classes, classes)
    P[:, pos] = proba
    P = np.clip(P, 1e-15, None)
    P /= P.sum(1, keepdims=True)
    yi = np.searchsorted(all_classes, y_true)

    out = {
        "acc": accuracy_score(yi, P.argmax(1)),
        "logloss": log_loss(yi, P, labels=np.arange(len(all_classes))),
    }
    present = np.unique(yi)
    try:
        if len(present) < 2:
            out["auc"] = np.nan
        elif len(all_classes) == 2:
            out["auc"] = roc_auc_score(yi, P[:, 1])
        else:
            Q = P[:, present] / P[:, present].sum(1, keepdims=True)
            out["auc"] = roc_auc_score(np.searchsorted(present, yi), Q, multi_class="ovr", average="macro")
    except ValueError:
        out["auc"] = np.nan
    return out


# ----------------------------------------------------------------------------- run
def cmd_run(args):
    import torch
    from tabicl import TabICLClassifier

    d_train, d_test = DEFAULTS[args.suite]
    args.max_train = d_train if args.max_train is None else (args.max_train or None)
    args.max_test = d_test if args.max_test is None else (args.max_test or None)

    os.makedirs(args.out_dir, exist_ok=True)
    out = f"{args.out_dir}/{args.suite}__{args.name}.csv"
    done = set()
    if os.path.exists(out):
        prev = pd.read_csv(out)
        done = set(zip(prev.dataset, prev.split.astype(str)))
    print(f"[{args.name}] suite={args.suite} max_train={args.max_train} max_test={args.max_test} -> {out}")
    if args.datasets:
        keep = set(args.datasets.split(","))

    for name, split, Xtr, ytr, Xte, yte in SUITES[args.suite](args):
        if (name, str(split)) in done or (args.datasets and name not in keep):
            continue
        row = dict(dataset=name, split=split, n_train=len(ytr), n_test=len(yte), n_feat=Xtr.shape[1],
                   n_class=len(np.unique(np.concatenate([ytr, yte]))))
        t0 = time.time()
        try:
            clf = TabICLClassifier(
                model_path=args.ckpt,
                allow_auto_download=False,
                n_estimators=args.n_estimators,
                device=args.device,
                random_state=args.seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(Xtr, ytr)
                proba = clf.predict_proba(Xte)
            row.update(metrics(yte, np.asarray(clf.classes_).astype(str), proba,
                               np.unique(np.concatenate([ytr, yte]))))
            row["error"] = ""
        except Exception as e:  # noqa: BLE001  keep going, record the failure
            traceback.print_exc()
            row.update(acc=np.nan, auc=np.nan, logloss=np.nan, error=f"{type(e).__name__}: {e}"[:300])
            torch.cuda.empty_cache()
        row["time"] = time.time() - t0
        pd.DataFrame([row]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
        print(f"  {name:45s} {str(split):6s} n={row['n_train']:>6d}/{row['n_test']:<6d} "
              f"acc={row['acc']:.4f} auc={row['auc']:.4f} ll={row['logloss']:.4f} {row['time']:.1f}s {row['error']}",
              flush=True)


# ----------------------------------------------------------------------------- summary
def cmd_summary(args):
    files = sorted(f for f in os.listdir(args.out_dir) if f.startswith(f"{args.suite}__") and f.endswith(".csv"))
    if args.models:
        want = args.models.split(",")
        files = [f"{args.suite}__{m}.csv" for m in want]
    res = {f[len(args.suite) + 2:-4]: pd.read_csv(f"{args.out_dir}/{f}") for f in files}
    if not res:
        print("no results")
        return
    # average over splits -> one row per dataset, keep only datasets finished by every model
    per = {m: r[r.error.isna()].groupby("dataset")[["acc", "auc", "logloss"]].mean() for m, r in res.items()}
    common = sorted(set.intersection(*(set(p.index) for p in per.values())))
    models = list(per)
    print(f"suite={args.suite}  datasets evaluated by all {len(models)} models: {len(common)}")
    for m, r in res.items():
        n_err = r.error.notna().sum()
        if n_err:
            print(f"  [{m}] {n_err} failed splits: {sorted(r[r.error.notna()].dataset.unique())}")

    rows = []
    for metric, higher in [("acc", True), ("auc", True), ("logloss", False)]:
        M = pd.DataFrame({m: per[m].loc[common, metric] for m in models})
        M = M.dropna()
        ranks = M.apply(lambda x: pd.Series(rankdata(-x if higher else x), index=x.index), axis=1)
        for m in models:
            rows.append(dict(model=m, metric=metric, mean=M[m].mean(), rank=ranks[m].mean()))
    tab = pd.DataFrame(rows).pivot(index="model", columns="metric", values=["mean", "rank"])
    tab.columns = [f"{b}_{a}" for a, b in tab.columns]
    cols = ["acc_mean", "acc_rank", "auc_mean", "auc_rank", "logloss_mean", "logloss_rank"]
    tab = tab[cols].sort_values("acc_rank")
    pd.set_option("display.width", 200)
    print(tab.round(4).to_string())

    if len(models) >= 2:
        print("\npairwise acc wins (row beats column, ties count 0.5):")
        A = pd.DataFrame({m: per[m].loc[common, "acc"] for m in models})
        W = pd.DataFrame(index=models, columns=models, dtype=float)
        for a in models:
            for b in models:
                W.loc[a, b] = ((A[a] > A[b]).sum() + 0.5 * (A[a] == A[b]).sum()) if a != b else np.nan
        print(W.to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--suite", choices=SUITES, default="val")
    r.add_argument("--name", required=True, help="model name used in result file")
    r.add_argument("--ckpt", required=True)
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--n_estimators", type=int, default=8)
    r.add_argument("--seed", type=int, default=42, help="TabICL ensemble seed")
    r.add_argument("--n_splits", type=int, default=2, help="val suite: number of random splits")
    r.add_argument("--tabarena_repeats", type=int, default=1, help="tabarena: repeats to use (3 folds each)")
    r.add_argument("--max_train", type=int, default=None, help="cap on context rows (0 = no cap)")
    r.add_argument("--max_test", type=int, default=None, help="cap on test rows (0 = no cap)")
    r.add_argument("--datasets", default="", help="comma-separated subset of dataset names")
    r.add_argument("--out_dir", default=RESULTS)

    s = sub.add_parser("summary")
    s.add_argument("--suite", choices=SUITES, default="val")
    s.add_argument("--models", default="", help="comma-separated model names (default: all)")
    s.add_argument("--out_dir", default=RESULTS)

    args = p.parse_args()
    {"run": cmd_run, "summary": cmd_summary}[args.cmd](args)


if __name__ == "__main__":
    main()
