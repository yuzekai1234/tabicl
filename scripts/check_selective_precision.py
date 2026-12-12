"""Audit row storage, encoder compute and ICL compute on held-out GP16 priors.

Run on A800 after cache_selective.sh:
    torchrun --standalone --nproc_per_node=8 scripts/check_selective_precision.py --name audit01
One validation file per rank, with all precision variants paired on each task.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from cache_selective import DESTINATION, MICRO, SOURCE, SOURCE_NAMES, _load
from tabicl.prior._genload import LoadPriorDataset


RESULTS = Path("/data/yzk/tabicl/results/selective")


# ---- Matched-task precision audit
def _metrics(logits: torch.Tensor, ref: torch.Tensor, y: torch.Tensor) -> dict[str, list]:
    """Compute one metric per synthetic task, along with KL from full FP32."""
    log_p = logits.float().log_softmax(-1)
    p_ref = ref.float().softmax(-1)
    return {
        "acc": (log_p.argmax(-1) == y).float().mean(-1).tolist(),
        "ce": F.nll_loss(log_p.transpose(1, 2), y, reduction="none").mean(-1).tolist(),
        "kl": F.kl_div(log_p, p_ref, reduction="none").sum(-1).mean(-1).tolist(),
        "disagreement": (log_p.argmax(-1) != p_ref.argmax(-1)).float().mean(-1).tolist(),
        "max_abs": (log_p.exp() - p_ref).abs().amax(dim=(1, 2)).tolist(),
    }


@torch.no_grad()
def main() -> None:
    """Check that the cache matches teacher inputs and quantify sensitivity of each stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--cache", default="rars_rows_fp32")
    args = parser.parse_args()
    if any(not p or p in (".", "..") or Path(p).name != p for p in (args.name, args.cache)):
        parser.error("Use single directory names")
    rank = int(os.environ.get("RANK", "0"))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    teacher, sha = _load()
    cache = DESTINATION / args.cache / "val" / f"batch_{rank:06d}.pt"
    state = torch.load(cache, map_location="cpu", weights_only=True)
    if sha != state["sha256"] or state["precision"] != "fp32":
        raise ValueError("Expected FP32 cache of the official teacher")
    prior = LoadPriorDataset(SOURCE / SOURCE_NAMES["val"], batch_size=MICRO, start_from=rank, delete_after_load=False)
    out = RESULTS / args.name
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for i, micro in enumerate(state["micros"]):
        x, y, d, length, splits = [t.to_padded_tensor(0.) if t.is_nested else t for t in next(prior)]
        n = micro["n"]
        if not (torch.equal(micro["y"], y.long()) and (splits == n).all()):
            raise ValueError("Cache and independent prior load disagree")
        x = x[:, :int(length[0]), :int(d.max())].cuda().float()
        y_train, y_test = y[:, :n].cuda().float(), y[:, n:].cuda().long()
        raw = teacher(x, y_train).float()
        variants = {"fp32": raw, "stored_fp16": micro["teacher"].cuda()}
        for name, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
            with torch.autocast("cuda", dtype=dtype):
                variants[f"all_{name}"] = teacher(x, y_train).float()
                rows = micro["rows"].cuda().float()
                variants[f"head_{name}"] = teacher.icl_predictor._icl_predictions(rows, y_train)[:, n:].float()
        for mode, logits in variants.items():
            metrics = _metrics(logits, raw, y_test)
            for j in range(len(x)):
                records.append(dict(task=rank * 64 + i * MICRO + j, mode=mode, n=n, d=int(d[j]),
                                    **{key: values[j] for key, values in metrics.items()}))
    path = out / f"precision_{rank:02d}.csv"
    with path.open("x") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"DONE rank={rank} records={len(records)}", flush=True)


if __name__ == "__main__":
    main()
