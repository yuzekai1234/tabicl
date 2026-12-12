#!/usr/bin/env bash
# Matched ablations of scripts/train_selective.sh on A800 in tabicl.
# Example: bash scripts/selective_readers.sh a14
# Compare subtracting the active evidence and learning only the memory reader.
set -euo pipefail
PREFIX=${1:?new prefix}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
STEPS=${STEPS:-256}
K=${K:-128}
ROOT=/data/yzk/tableicl/checkpoints/rars
export GPUS SAVE=$STEPS READER_LR=0.002
[[ $PREFIX =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
for variant in all_frozen delta_joint all_joint; do
    NAME="${PREFIX}_${variant}"
    MODE=reader_${variant%_*}
    if [[ $variant == *_frozen ]]; then
        export FREEZE_ICL=True
    else
        export FREEZE_ICL=False
    fi
    bash scripts/train_selective.sh "$NAME" "$MODE" "$K" "$STEPS" 1e-5
    bash scripts/eval_selective.sh "${NAME}_dev" \
        --suite val --max_train 8192 --max_test 256 --n_estimators 2 --ks 128 512 --no-amp \
        --ckpt "$ROOT/$NAME/step-$STEPS.ckpt" --methods "$MODE" shared full
done
