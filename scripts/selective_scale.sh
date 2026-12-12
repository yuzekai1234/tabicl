#!/usr/bin/env bash
# First scale-up of the improving a13_delta_pilot. Run inside tabicl on eight A800s.
# bash scripts/selective_scale.sh a15_delta
# Retain identical optimizer, fixed official base and active set. Evaluate the
# longer schedule at several checkpoints; each evaluation has its own directory.
set -euo pipefail
NAME=${1:?provide a fresh name}
MODE=${MODE:-reader_delta}
export GPUS=0,1,2,3,4,5,6,7
export FREEZE_ICL=${FREEZE_ICL:-True}
export READER_LR=${READER_LR:-0.002}
export SAVE=${SAVE:-512}
K=${K:-128}
STEPS=${STEPS:-2048}
ROOT=/data/yzk/tableicl/checkpoints/rars
[[ $NAME =~ ^[a-zA-Z0-9_-]+$ && $STEPS =~ ^[1-9][0-9]*$ && $SAVE =~ ^[1-9][0-9]*$ ]] || exit 2
(( STEPS % SAVE == 0 )) || exit 2
bash scripts/train_selective.sh "$NAME" "$MODE" "$K" "$STEPS" 1e-5
for ((step=SAVE; step<=STEPS; step+=SAVE)); do
    bash scripts/eval_selective.sh "${NAME}_s$step" \
        --suite val --max_train 8192 --max_test 256 --n_estimators 2 --ks 128 256 512 1024 --no-amp \
        --ckpt "$ROOT/$NAME/step-$step.ckpt" --methods "$MODE" shared full
done
