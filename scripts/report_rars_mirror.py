"""Measure the label-moment objective and its relation to prediction quality.

    python scripts/report_rars_mirror.py --out uj_mirror
    python scripts/report_rars_mirror.py --probe mmprobe1

Development data only. Every intervention has a same-layer and same-width
control. Report the numerical difference made by the padding separately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _rars_lab import RUNS
from _rars_mirror_attention import COLUMNS, PAIRS, PLANS
from _rars_reg_data import file_hash
from report_rars_cascade import _classroom
from report_rars_signal_trials import KEYS, _aggregate, _categorical, _continuous, _improvement
from study_rars_reg_bank import ROOT, result_path, schedule


# ---- Start with predictions on the original scale. Subtract only after averaging the three trial scores.
LABELS = ("classification", "regression")
PADS = ("pad", "early_pad", "late_pad", "field_pad", "base_pad")
ID = ["family", "suite", "dataset", "trial", "arm"]


def _prediction(repeats: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    treatments = []
    for family, raw in zip(LABELS, (_categorical("qmirror", repeats), _continuous("rmirror1")), strict=True):
        data = pd.DataFrame(raw)
        fused = {"write": "fixed60"} if family == LABELS[0] else {"write_w0": "fixed0", "write_w1": "fixed1"}
        fused["unfused_vs_locked"] = "unfused"
        metrics = ["candidate", "candidate_r2"] if family == LABELS[1] else ["candidate"]
        natural = data[data.contrast.eq("write" if family == LABELS[0] else "write_w0")]
        same = natural[natural.arm.eq("field_pad")]
        check = same.merge(natural[natural.arm.eq("pad")], on=["suite", "dataset", "metric", "trial"],
                           suffixes=("_a", "_b"), validate="1:1")
        if not len(check) or any(not check[k+"_a"].equals(check[k+"_b"]) for k in metrics):
            raise ValueError("Equal-width null interventions disagree")
        for label, name in fused.items():
            sub = data[data.contrast.eq(label)].copy()
            if set(sub.arm) != {"old", *PLANS}:
                raise ValueError(("Plan mismatch", label, set(sub.arm)))
            index = ["suite", "dataset", "metric", "trial", "arm"]
            ref = sub.set_index(index, verify_integrity=True)
            for key, baseline in PAIRS.items():
                part = sub[sub.arm.eq(key)].copy()
                left = part.assign(arm=baseline).set_index(index)
                control = ref.loc[left.index]
                for field in metrics:
                    part[field.replace("candidate", "reference")] = control[field].to_numpy()
                treatments.append(part.assign(contrast="moment_"+name))
            if name != "unfused":
                pad = sub[sub.arm.isin(PADS)].copy()
                pos = pad.arm.ne("base_pad")
                for field in metrics:
                    match = pad[pos].assign(arm="old").set_index(index)
                    pad.loc[pos, field.replace("candidate", "reference")] = ref.loc[match.index, field].to_numpy()
                treatments.append(pad.assign(contrast="padding_"+name))
                treatments.append(sub[sub.arm.eq("old")].assign(contrast="natural_"+name))
    draws = pd.concat(treatments, ignore_index=True)
    counts = draws.groupby(KEYS).size()
    expected = np.where(counts.index.get_level_values("family") == LABELS[0], repeats, 3)
    if draws.duplicated(KEYS+["trial"]).any() or not counts.eq(expected).all():
        raise ValueError("Unbalanced paired repetitions")
    table = draws.drop(columns=["repeat", "trial"]).groupby(KEYS, as_index=False).mean(numeric_only=True)
    return _improvement(draws), _improvement(table)


# ---- Count actual traces per head and row. Macro-average probabilities and losses by table.
def _trace(family: str, row: dict, tensor: torch.Tensor) -> list[dict]:
    k, q, n = row["k"], row["q"], row["n"]
    if (k != (n+3)//4 or tensor.ndim != 5 or tensor.size(1) != len(PLANS)
            or tensor.shape[-2:] != (2, len(COLUMNS)) or not torch.isfinite(tensor).all()):
        raise ValueError("Wrong budget or trace shape")
    views, _, heads, _, _ = tensor.shape
    if family == LABELS[1] and views != row["diagnostics"]["views"]:
        raise ValueError("View count changed")
    width = row["c"] if family == LABELS[0] else 32
    extra = ((width+7)//8)*8
    values = tensor.numpy().astype(float)
    if (not np.all(values[..., 0] == np.array([k, q]))
            or not np.all(values[..., 1] == values[0, 0, 0, 0, 1]) or not np.all(values[..., 2] == extra)):
        raise ValueError(("Wrong dimensions", family, row["dataset"], width, values[0, 0, 0, 0, :3]))
    native = int(values[0, 0, 0, 0, 1])
    records = []
    for j, (arm, (layer, mode)) in enumerate(PLANS.items()):
        matrix = 4*views*heads*(q+k)*k*(native+2*extra if arm in PAIRS else extra)
        if arm in PAIRS:
            ref = list(PLANS).index(PAIRS[arm])
            if not np.array_equal(values[:, j, :, :, 3], values[:, ref, :, :, 3]):
                raise ValueError(("Different pre-intervention attention", arm))
        for h in range(heads):
            for i, region in enumerate(("support", "query")):
                x = values[:, j, h, i, :]
                if arm in PADS and (not (x[:, 3] == x[:, 4]).all() or x[:, 5:].any()):
                    raise ValueError("A null intervention should not move its own objective")
                units = k if region == "support" else q
                stats = dict(zip(COLUMNS, x.mean(0), strict=True))
                stats["max_increase"] = x[:, 7].max()
                stats["count"] = views*units
                stats["increased_rows"] = round(x[:, 5].sum()*units)
                stats["above_rows"] = round(x[:, 6].sum()*units)
                stats["decrease"] = stats["before"]-stats["after"]
                records.append(dict(family=family, suite=row["suite"], dataset=row["dataset"], n=n,
                                    trial=row["trial"], k=k, q=q, layer=layer, head_idx=h, region=region,
                                    arm=arm, mode=mode, views=views, extra_matrix=matrix,
                                    net_matrix=matrix-4*views*heads*(q+k)*k*extra, **stats))
    return records


def _load(probe: str | None, repeats: int = 3) -> pd.DataFrame:
    rows = []
    tags = ["qmirror"+suffix for suffix in ("1", "2", "3", "b1", "b2", "b3")[:repeats]]
    for tag in ([probe] if probe else tags):
        if probe:
            entries = [json.loads(x) for f in (RUNS / probe).glob("part_*.jsonl") for x in f.read_text().splitlines()]
        else:
            entries = list(_classroom(tag).values())
        if not entries:
            raise ValueError("No class traces")
        for entry in entries:
            trace = torch.load(RUNS / tag / f"{entry['id']}.pt", map_location="cpu", weights_only=True)
            rows.extend(_trace(LABELS[0], entry, trace))
    count = 0
    for task, trial in schedule(["internal"]):
        path = result_path(ROOT / "rmirror1", task, trial)
        if not path.is_file() and probe:
            continue
        row = torch.load(path, map_location="cpu", weights_only=True)
        if row["mode"] != "mirror" or row["trial"] != trial or row["protocol"] != "single":
            raise ValueError("Invalid development regression sample")
        rows.extend(_trace(LABELS[1], row, row["similarity"]))
        count += 1
        if count >= 4 and probe:
            break
    if count == 0 or (not probe and count != 198):
        raise ValueError("Missing regression controls")
    return pd.DataFrame(rows)


def _analysis(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Use all real rows for violation rates. Report the corresponding macro rate independently."""
    if data.duplicated(ID+["region", "head_idx"]).any():
        raise ValueError("Repeated trace")
    keys = ["family", "suite", "dataset", "region", "arm"]
    values = dict.fromkeys(["n", "k", "q", "layer", "extra_matrix", "net_matrix", "before", "after",
                            "decrease", "increases", "above_1e_minus5", "value_rms"], "mean")
    values.update(max_increase="max", count="sum", increased_rows="sum", above_rows="sum")
    table = data.groupby(keys, as_index=False).agg(values)
    heads = data.groupby(keys+["head_idx"], as_index=False).agg(values)
    summary = []
    for (family, region, arm), g in table.groupby(["family", "region", "arm"]):
        for band, group in (("all", g), ("long", g[g.n >= 16384]), ("small", g[g.n <= 1500])):
            if group.empty:
                continue
            summary.append(dict(family=family, region=region, arm=arm, band=band, tables=len(group),
                                gain=group.decrease.mean(), before=group.before.mean(), after=group.after.mean(),
                                down=int((group.decrease > 0.).sum()), up=int((group.decrease < 0.).sum()),
                                value_rms=group.value_rms.mean(), expected_rows=group["count"].sum(),
                                exceptions=group.increased_rows.sum(), above=group.above_rows.sum(),
                                macro_exception_rate=group.increases.mean(), max_increase=group.max_increase.max(),
                                matrix=group.extra_matrix.mean(), net_matrix=group.net_matrix.mean()))
    return table, heads, pd.DataFrame(summary)


def _associations(traces: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    """Descriptive cross-table rank correlation. Exclude constant changes instead of assigning a sign."""
    out = []
    matches = paired[paired.contrast.isin(["moment_fixed60", "moment_fixed0"])]
    joined = matches.merge(traces, on=["family", "suite", "dataset", "arm"], how="left", validate="m:m",
                           suffixes=("", "_trace"))
    if len(joined) != 2*len(matches) or joined.decrease.isna().any():
        raise ValueError("Missing trace-to-score association")
    for key, g in joined.groupby(["family", "metric", "region", "arm"]):
        panels = [("all", g)] if key[0] == LABELS[1] else []
        panels += list(g.groupby("suite"))
        if key[1] in ("accuracy", "rmse"):
            panels += [("long", g[g.n >= 16384]), ("small", g[g.n <= 1500])]
        for band, group in panels:
            if len(group) < 2:
                continue
            for marker in ("decrease", "value_rms"):
                x, y = group[marker], group.gain
                corr = float(x.rank().corr(y.rank())) if x.nunique() > 1 and y.nunique() > 1 else None
                out.append(dict(family=key[0], metric=key[1], region=key[2], arm=key[3],
                                band=band, marker=marker, tables=len(x), signal=x.mean(), gain=y.mean(),
                                favorable_both=((x > 0.) & (y > 1.e-10)).sum(),
                                favorable_proxy_only=((x > 0.) & (y < -1.e-10)).sum(), spearman=corr))
    return pd.DataFrame(out)


def main() -> None:
    """Summarize both tasks using observations reserved for mechanism development."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    parser.add_argument("--repeats", type=int, choices=(3, 6), default=3)
    parser.add_argument("--probe", help="Verify the tensor-only pipeline on a small completed run")
    args = parser.parse_args()
    if not ((args.probe or args.out or "").isidentifier()):
        parser.error("Specify run identifier")
    data = _load(args.probe, args.repeats)
    traces, heads, objective = _analysis(data)
    print("validated traces", len(data), len(traces), len(heads))
    if args.probe:
        return
    draws, tables = _prediction(args.repeats)
    summary = _aggregate(tables)
    stability = _aggregate(draws, False)
    corr = _associations(traces, tables)
    dest = ROOT / args.out
    dest.mkdir(exist_ok=False)
    for name, frame in dict(draws=draws, tables=tables, traces=traces, heads=heads, objective=objective, summary=summary,
                            stability=stability, associations=corr).items():
        frame.to_csv(dest / f"{name}.csv", index=False, float_format="%.17g", lineterminator="\n")
    rec = dict(script=file_hash(Path(__file__)), traces=len(data), pairs=len(draws), repeats=args.repeats,
               files={f.name: file_hash(f) for f in dest.glob("*.csv")})
    (dest / "manifest.json").write_text(json.dumps(rec, sort_keys=True, indent=2)+"\n")
    print("verified scores", len(tables), "associations", len(corr))


if __name__ == "__main__":
    main()
