#!/usr/bin/env bash
# Adapt the frozen-base reader to longer contexts from generate_selective_prior.sh.
# On A800: bash scripts/selective_long.sh a16_long
# Compared with selective_scale.sh, use K=256 and lower the reader learning
# rate after stage 1. Only the reader is updated. No optimizer state is resumed.
set -euo pipefail

NAME=${1:?new experiment name}
ROOT=/data/yzk/tableicl
export BASE_CKPT=${BASE_CKPT:-$ROOT/checkpoints/rars/a15_delta/step-2048.ckpt}
export ROW_CACHE=${ROW_CACHE:-$ROOT/graph_enc/rars_long01_rows}
export MODE=reader_delta FREEZE_ICL=True
export READER_LR=${READER_LR:-0.0004}
export STEPS=${STEPS:-128} SAVE=${SAVE:-64} K=${K:-256}
[[ -f "$BASE_CKPT" && -d "$ROW_CACHE/val" && -d "$ROW_CACHE/train" ]] || exit 2
bash scripts/selective_scale.sh "$NAME"
