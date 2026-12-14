#!/usr/bin/env bash
# Based on selective_router.sh and train_selective.sh. The frozen experts see
# disjoint support contexts. Learn only a bounded correction of the log pool.
# A800 with conda tabicl: bash scripts/selective_mixer.sh a76_pilot
set -euo pipefail

NAME=${1:?fresh run name}
ROOT=/data/yzk/tableicl/checkpoints/rars
K=${K:-512}
STEPS=${STEPS:-256}
export GPUS=0,1,2,3,4,5,6,7
export FREEZE_ICL=True
export READER_LR=${READER_LR:-0.003} READER_WIDTH=${READER_WIDTH:-32}
export TEACHER_WEIGHT=${TEACHER_WEIGHT:-0.9}
export SAVE=${SAVE:-$STEPS}
[[ $NAME =~ ^[a-zA-Z0-9_-]+$ && ! -e "$ROOT/$NAME" ]] || exit 2
[[ $K =~ ^[1-9][0-9]*$ && $STEPS =~ ^[1-9][0-9]*$ && $READER_WIDTH =~ ^[1-9][0-9]*$ ]] || exit 2
# The actual context length also depends on the number of regions
# (two or four) and the total fraction (50%, 75%, 90%, 100%).
exec bash scripts/train_selective.sh "$NAME" reader_mixer "$K" "$STEPS" 1e-5
