#!/usr/bin/env bash
# Based on scripts/train_selective_anchor.sh. Independent equal-step pilots,
# same optimizer, seed, student and divisors. Only the prior length changes.
# Usage on A800: bash scripts/selective_anchor_bounded.sh a88
set -euo pipefail

NAME=${1:?new prefix}
DATA=/data/yzk/tableicl
ROOT=/data/yzk/tabicl
[[ $NAME =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
for suffix in short long; do
    [[ ! -e "$DATA/checkpoints/rars/${NAME}_$suffix" && ! -e "$ROOT/logs/selective/${NAME}_$suffix" ]] || exit 2
done
# The A85 label shift degraded validation. Keep only bounded feature messages.
export FEATURE_ONLY=True RELATIVE_LIMIT=0.1 STEPS=192 SAVE=192 DIVISORS=4,2,8
ROW_CACHE="$DATA/graph_enc/rars_rows_fp32" bash scripts/train_selective_anchor.sh "${NAME}_short" keys 0 0
ROW_CACHE="$DATA/graph_enc/rars_long02_rows" bash scripts/train_selective_anchor.sh "${NAME}_long" keys 0 0
