#!/usr/bin/env bash
# Follow-up to scripts/selective_long.sh after the improving 128-step pilot.
# Run inside the tabicl environment on A800-80G-8 with a new directory name:
#   bash scripts/selective_adapt_long.sh a30_long
# After a27_scale, retain a15_delta as the better starting point. Training sees
# only GP16 priors. Both real development suites are evaluation-only.
set -euo pipefail

NAME=${1:?new experiment name}
ROOT=/data/yzk/tableicl
export BASE_CKPT=${BASE_CKPT:-$ROOT/checkpoints/rars/a15_delta/step-2048.ckpt}
export ROW_CACHE=${ROW_CACHE:-$ROOT/graph_enc/rars_long02_rows}
export K=${K:-256} STEPS=${STEPS:-1024} SAVE=${SAVE:-256}
export MODE=reader_delta READER_SCOPE=both READER_DYNAMIC=True
export READER_LR=${READER_LR:-0.0004}

[[ -f "$BASE_CKPT" && -d "$ROW_CACHE/val" && -d "$ROW_CACHE/train" ]] || exit 2
[[ -f "$ROW_CACHE/train/source_000000.json" && -f "$ROW_CACHE/val/source_000000.json" ]] || exit 2
# Start from trained weights only. The shared recipe verifies the original
# teacher identity and refuses any existing output directory.
bash scripts/selective_validate_scale.sh "$NAME"
