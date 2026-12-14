"""The 27 unused OpenML FOREX hourly High tables from the preregistration.

    python scripts/_selective_chronology.py --name calendar_336

On A800 only. Download the individual public files locally with
fetch_selective_forex.ps1, then transfer the original bytes to the same
ignored directory. See docs/selective_forex_plan.md for source and scope.
"""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import re

import numpy as np
import pandas as pd

from eval_selective import RESULTS


# ---- Source bytes and chronology. Never fetch or replace a file here.
SOURCE = Path(__file__).resolve().parents[1] / "_tmp_scripts/rars_forex"
FILES = {
    "FOREX_audchf-hour-High": (41709, "00fe76943c1320ca5917003aaebd3bf4976959915a9708589fb904821be9ee7b"),
    "FOREX_eurcad-hour-High": (41712, "0fae6bbc204d5ff49eb7fb64d1f85c0fd3f0a21fb289b6612544dc01aa23fe25"),
    "FOREX_eurhuf-hour-High": (41715, "bcb64cdf628338aa85155362bf788075e9727e9a9a7e7772de50066a42ef4897"),
    "FOREX_cadchf-hour-High": (41723, "2321c856b72f2708844a0453d6123eadfbb54ba8cbc983eb4d97b13194716b5a"),
    "FOREX_eurhkd-hour-High": (41739, "16b17daa6f75219b6eb9342b758ea77b12167df6bbec99dd4526431fbed63746"),
    "FOREX_eurgbp-hour-High": (41742, "d09b20302fecdadf06115be9f4b3fa47e969d40338c357137c265e04baa3fee6"),
    "FOREX_eurtry-hour-High": (41759, "bf558729c81031aa40f5c724d6372310a15a23eb8feb9332539f0c7b2bfda2db"),
    "FOREX_eurnok-hour-High": (41768, "730cb03d547897f9e6c44a88933a2c5dcd507a491e278aa03824aa9aeee733f1"),
    "FOREX_eurjpy-hour-High": (41777, "839242b23d60211aaa7cf3fb2f23707d646d08005461296848ad4ff8c455bba0"),
    "FOREX_eursek-hour-High": (41779, "46c673bb21e1f4db3b745e6d56dac99d8fa6513ee7a22c1d1163578472dfbb81"),
    "FOREX_usdchf-hour-High": (41780, "6456e8ef0ccb7381519c6650f32a0b7321911cb5793ea2e4148a9f08279c8c26"),
    "FOREX_eurpln-hour-High": (41787, "1d9792bf5acf1e416c2d7b2270c24e9650d507a4a742a09fc0b806fbd89b2cd3"),
    "FOREX_eurrub-hour-High": (41805, "35f80f0082835c464757a1476b15527de8e0a15ac691e8d3b9a47e5e41596eca"),
    "FOREX_usddkk-hour-High": (41816, "427539e056922458f46c8635fd58a606367ad3baa3609be4657fe52141e9e5b4"),
    "FOREX_chfsgd-hour-High": (41820, "3bf24c2925d162f5b5f8cdfcbbcb8f0e7750536d27f77abef2f1716330780d14"),
    "FOREX_audnzd-hour-High": (41825, "b0f1facd029a2c4abbbaa5f48bc678c8f88547636825b10aea6ae86311e3b609"),
    "FOREX_usdcad-hour-High": (41828, "b4361390fb1f1842e531ac9cfdac87f34a062b94f0097a0aa63ecc0e7df9f772"),
    "FOREX_euraud-hour-High": (41835, "7a4d463c802e7e1dd3ae0a32fa566b0b8b0559b79de37994008660d454c9c46a"),
    "FOREX_eurchf-hour-High": (41842, "4cdf7e1d5008c2678ef28bb65d805c9384a070ecff0f263ee336a6221b84e100"),
    "FOREX_usdjpy-hour-High": (41851, "c3e7fbd3384eba9bfc6d73e8710720b8f3856dd4dd4cce0a9bfd1939ccd4832b"),
    "FOREX_eurdkk-hour-High": (41856, "e079c6074018ec94a920126afdd931b4435d59e377ae0080f5bdfe1a81c13cf4"),
    "FOREX_eurusd-hour-High": (41873, "e777224c49139c8598d1a90ac498df2faadee03ac9cfdf38429f2e6236b8fe21"),
    "FOREX_gbpusd-hour-High": (41879, "218ee23afbb5531584c7537d88fe58e7142d15e017fea8058910d3858dd43401"),
    "FOREX_chfjpy-hour-High": (41881, "dbd770944bbeaf33fee35dfa12b276b33eb22ca52db17230a7d2322edf4ca291"),
    "FOREX_eurnzd-hour-High": (41883, "2cc2f7c37d0615d91cbf09e6481aabab165b6c06989c201f15cc87c455485920"),
    "FOREX_nzdusd-hour-High": (41884, "29d1d50cdb6d5664164a5183280196452a6ef6c37f1966aa4cf51abdb577ce46"),
    "FOREX_eursgd-hour-High": (41893, "fced1ef7338c4e0ff7186f5d20441c4c366c093f1613934dd0365467d2a0b4ef"),
}
FEATURES = [a + "_" + b for a in ("Bid", "Ask") for b in ("Open", "High", "Low", "Close", "Volume")]
TIME = "%Y-%m-%dT%H:%M:%S"
SPLIT = "last20-gap1"
SUITE = "forex_time"
CATALOG = RESULTS / "calendar_336/summary.csv"


def _split(stamps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort stably, hold out the last fifth and drop the preceding observation."""
    if stamps.ndim != 1 or len(stamps) < 10 or pd.isna(stamps).any():
        raise ValueError("Need valid dates")
    ids = np.argsort(stamps, kind="stable")
    cut = 4 * len(ids) // 5
    first = np.searchsorted(stamps[ids], stamps[ids[cut]], side="left")
    if first < 2:
        raise ValueError("No room for the gap")
    return ids[:first - 1], ids[first:]


def _arff(blob: bytes, name: str) -> pd.DataFrame:
    header, delimiter, rows = blob.partition(b"@data")
    lines = [s.strip() for s in header.decode("utf8").splitlines() if s.strip().startswith("@")]
    fields = [s.split()[1] for s in lines[1:]]
    if not delimiter or lines[:1] != ["@relation " + name] or fields != ["Timestamp", *FEATURES, "Class"]:
        raise ValueError("OpenML feature list or task changed")
    frame = pd.read_csv(BytesIO(rows), header=None, quotechar="'", skipinitialspace=True,
                        comment="%", dtype={len(fields) - 1: str})
    if frame.shape[1] != len(fields):
        raise ValueError("Unexpected ARFF row")
    frame.columns = fields
    if set(frame["Class"]) != {"True", "False"}:
        raise ValueError("Unexpected target")
    return frame


def load(name: str) -> tuple[tuple, dict]:
    """Return features, the original binary class and disjoint source row indices."""
    number, sha = FILES[name]
    path = SOURCE / f"dataset_{number}.arff"
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError("Different ARFF bytes")
    df = _arff(blob, name)
    time = pd.to_datetime(df["Timestamp"], format=TIME, errors="raise").to_numpy()
    order = np.argsort(time, kind="stable")
    train, test = _split(time)
    gap = order[len(train)]
    # Class is a published next-hour target. Inspect no prediction or
    # class statistic to set the boundary or to decide column membership.
    if (len(time) != 43825 or len(df) != len(train) + len(test) + 1
            or time[gap] >= time[test[0]] or time[train[-1]] > time[gap]):
        raise ValueError("Incorrect chronological split")
    x = df.loc[:, FEATURES].astype("float64")
    y = df["Class"].to_numpy(dtype=str)
    if not np.isfinite(x.to_numpy()).all() or not all(len(np.unique(y[i])) == 2 for i in (train, test)):
        raise ValueError("Unexpected schema or single class split")
    batch = (SPLIT, x.iloc[train].reset_index(drop=True), y[train],
             x.iloc[test].reset_index(drop=True), y[test], train, test)
    row = dict(dataset=name, identifier=number, sha256=sha, n=len(train), q=len(test), d=x.shape[1], c=2,
               first=str(time[train[0]]), train_end=str(time[train[-1]]), omitted=str(time[gap]),
               test_start=str(time[test[0]]), end=str(time[test[-1]]), gap_id=gap,
               reordered=int((order != np.arange(len(time))).sum()), duplicate_dates=len(time) - len(np.unique(time)))
    return batch, row


def inventory(args: argparse.Namespace) -> tuple[list, argparse.Namespace]:
    """Require the entire named collection, with no after-the-fact exclusions."""
    if args.collection != SUITE or args.names:
        raise ValueError("The primary cohort cannot be filtered")
    rows = pd.read_csv(CATALOG)
    if rows.dataset.tolist() != list(FILES):
        raise ValueError("Calendar registration incomplete")
    return [dict(row, suite=SUITE, family="forex", strict_source=False, splits=1)
            for row in rows.to_dict("records")], args


def tables(args: argparse.Namespace, task: dict):
    """Recheck the archive, dimensions, split boundaries and omission at the worker."""
    batch, actual = load(task["dataset"])
    if args.collection != SUITE or any(task[k] != value for k, value in actual.items()):
        raise ValueError("Calendar or input mismatch")
    yield batch


def main() -> None:
    """Record only source and split metadata before running any inference."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    args = p.parse_args()
    if not re.fullmatch(r"[a-z0-9_]+", args.name) or len(FILES) != 27:
        p.error("Invalid registration")
    frame = pd.DataFrame([load(name)[1] for name in FILES])
    dst = RESULTS / args.name
    dst.mkdir(exist_ok=False)
    frame.to_csv(dst / "summary.csv", index=False, mode="x")
    print(frame.groupby(["n", "q", "d", "first", "test_start", "end", "reordered", "duplicate_dates"]).size())


if __name__ == "__main__":
    main()
