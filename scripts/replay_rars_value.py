"""Sealed prediction replay of predict_rars_value.predict_rars on A800.

    python scripts/replay_rars_value.py --out results/value/sealed --worker 0 --workers 1

Mask TabArena evaluation labels in memory and do not open any TALENT evaluation
label files. Use trial 17 on data-independent cases from each suite. Archive
comparison occurs only after the one-shot prediction function returns.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import torch

from compare_selective_paper import bench, scale
from predict_rars_value import predict_rars
from study_rars_joint import TALENT
from study_rars_value import BASE, fingerprint, manifest


# ---- No external labels
def inputs(task: dict) -> tuple:
    """Load raw features of both sets and the training labels only."""
    name = task["dataset"]
    if task["suite"] == "talent":
        bench.BENCH = str(TALENT.parent.parent)
        x, y = bench._load_talent(name, "train")
        folder = TALENT / name
        cols = []
        numerical = folder / "N_test.npy"
        categorical = folder / "C_test.npy"
        if numerical.is_file():
            n = np.load(numerical, allow_pickle=True).astype(float)
            cols.append(pd.DataFrame(n, columns=[f"n{i}" for i in range(n.shape[1])]))
        if categorical.is_file():
            c = np.load(categorical, allow_pickle=True)
            cols.append(pd.DataFrame(c, columns=[f"c{i}" for i in range(c.shape[1])]).astype(str).astype("category"))
        return x, y, pd.concat(cols, axis=1), "0"
    stem = scale.BENCH / "tabarena" / f"{int(task['openml'])}_{name}"
    folds = json.loads(Path(f"{stem}_splits.json").read_text())["splits"]
    item = next(s for s in folds if s["repeat"] == 0 and s["fold"] == 0)
    tr, te = item["train"], item["test"]
    df = pd.read_parquet(f"{stem}.parquet")
    df[bench.TARGET] = df[bench.TARGET].astype(object)
    df.iloc[te, df.columns.get_loc(bench.TARGET)] = None
    if not df.iloc[te][bench.TARGET].isna().all():
        raise ValueError("Could not mask target")
    y = df.iloc[tr][bench.TARGET].astype(str).to_numpy()
    x = df.drop(columns=bench.TARGET)
    return x.iloc[tr], y, x.iloc[te], "r0f0"


def cases() -> list[int]:
    """Shortest, median, longest, widest plus first ordinary and coded multiclass tables."""
    fields = []
    for i in range(238):
        record = json.loads((BASE / "original" / f"{i}.json").read_text())
        fields.append({k: record[k] for k in ("idx", "suite", "n", "d", "c")})
    take = []
    for _, group in pd.DataFrame(fields).groupby("suite"):
        by_n = group.sort_values(["n", "idx"])
        take.extend(by_n.idx.iloc[[0, len(group)//2, -1]].tolist())
        take.append(group.sort_values(["d", "idx"]).idx.iloc[-1])
        for rows in (group[group.c.between(3, 10)], group[group.c > 10]):
            if len(rows):
                take.append(rows.sort_values(["c", "n", "idx"]).idx.iloc[0])
    return sorted(set(map(int, take)))


def run(i: int, task: dict, out: Path) -> None:
    """Compare logits, probabilities and selected indices without accessing outcomes."""
    x, y, q, key = inputs(task)
    actual_seed = bench._seed(task["dataset"], key, 17)
    for arm in ("raw", "proposed"):
        path = out / f"{i}_{arm}.json"
        if path.exists():
            continue
        print("begin", i, task["dataset"], arm, flush=True)
        prediction = predict_rars(x, y, q, seed=actual_seed, arm=arm)
        data = torch.load(BASE / "main" / f"{i}.pt", weights_only=True, map_location="cpu")
        item = data["rows"][0]
        if (item["trial"] != 17 or item["seed"] != actual_seed or data["meta"]["split"] != key
                or not np.array_equal(np.unique(y), prediction.classes)
                or not np.array_equal(item["ids"].numpy(), prediction.indices)):
            raise ValueError("Sealed predictor changed rows, seed or vocabulary")
        stored = torch.load(BASE / "logits" / "main" / f"{i}_17.pt", weights_only=True, map_location="cuda")[arm]
        expected = stored.softmax(1).cpu().numpy()
        drift = float(np.max(np.abs(expected - prediction.probabilities)))
        changed = int(np.sum(expected.argmax(1) != prediction.probabilities.argmax(1)))
        if prediction.native_passes != (1 if len(prediction.classes) <= 10 else 2):
            raise ValueError("Wrong number of native passes")
        record = dict(**data["meta"], arm=arm, seed=actual_seed, assigned=item["assigned"],
                      passes=prediction.native_passes, max_probability_drift=drift, changes=changed,
                      identical=fingerprint(stored) == fingerprint(torch.as_tensor(prediction.logits)),
                      max_logit_drift=float(np.max(np.abs(stored.cpu().numpy()-prediction.logits))))
        print("finished", i, arm, record["identical"], drift, changed, flush=True)
        with path.open("x") as fp:
            fp.write(json.dumps(record, allow_nan=False))
        if drift > 1.e-4 or changed:
            raise ValueError("Replay needs manual inspection")
        torch.cuda.empty_cache()


def main() -> None:
    """Select cases by dimensions alone."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    warnings.filterwarnings("once")
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = manifest()
    for i in cases()[args.worker::args.workers]:
        run(i, jobs[i][0], args.out)


if __name__ == "__main__":
    main()
