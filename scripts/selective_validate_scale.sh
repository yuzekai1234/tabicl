#!/usr/bin/env bash
# Extend scripts/selective_scale.sh after a15_delta/a16_long improved fixed-K
# development AUC and log loss. Keep the frozen backbone and 64 tasks per step.
# A800, tabicl environment: bash scripts/selective_validate_scale.sh a27_scale
# For stage 2, use a fresh run name plus a stage-1 BASE_CKPT and long ROW_CACHE.
set -euo pipefail

NAME=${1:?fresh experiment name}
ROOT=/data/yzk/tableicl
export GPUS=0,1,2,3,4,5,6,7
export MODE=${MODE:-reader_delta}
export ROW_CACHE=${ROW_CACHE:-$ROOT/graph_enc/rars_rows_fp32}
export FREEZE_ICL=True
export READER_LR=${READER_LR:-0.002}
export STEPS=${STEPS:-4096} SAVE=${SAVE:-2048} K=${K:-128}
export FIRST=${FIRST:-0}
DIR=$ROOT/checkpoints/rars/$NAME

[[ $NAME =~ ^[a-zA-Z0-9_-]+$ && ! -e $DIR && $MODE =~ ^reader_[a-z0-9_]+$ ]] || exit 2
[[ $STEPS =~ ^[1-9][0-9]*$ && $SAVE =~ ^[1-9][0-9]*$ && $K =~ ^[1-9][0-9]*$ ]] || exit 2
(( STEPS % SAVE == 0 && STEPS % 8 == 0 )) || exit 2
[[ -z ${BASE_CKPT:-} || -f $BASE_CKPT ]] || exit 2
# Twice the original stage-1 length, using different prior files at every step.
# The nested recipe evaluates the original val suite at every save.
bash scripts/selective_scale.sh "$NAME"
for ((step=SAVE; step<=STEPS; step+=SAVE)); do
    # Dataset names are pinned in _selective_splits.py. Do not touch test suites.
    bash scripts/eval_selective.sh "${NAME}_long$step" \
        --suite longdev --max_train 32768 --max_test 512 --n_estimators 2 --no-amp \
        --ks 512 1024 2048 4096 --ckpt "$DIR/step-$step.ckpt" \
        --methods full shared "$MODE" reader_cells reader_conflict reader_pool
done
