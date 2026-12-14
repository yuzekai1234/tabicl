#!/usr/bin/env bash
# Source: a13_delta_pilot in scripts/train_selective.sh. Hold data, steps, K
# and optimizer fixed while testing capacity of the globally shared KV map.
# A800 example: bash scripts/selective_capacity.sh a31_wide 64
set -euo pipefail
NAME=${1:?new run name}
export READER_WIDTH=${2:?per-head width}
export GPUS=0,1,2,3,4,5,6,7
export FREEZE_ICL=True READER_LR=0.002
export READER_DEPTHS=3,6,8,10 READER_SCOPE=both READER_DYNAMIC=True
ROOT=/data/yzk/tableicl/checkpoints/rars
STEPS=256
K=128
[[ "$NAME" =~ ^[a-zA-Z0-9_-]+$ && ! -e "$ROOT/$NAME" ]] || exit 2
[[ "$READER_WIDTH" =~ ^(16|32|64|128)$ ]] || exit 2
bash scripts/train_selective.sh "$NAME" reader_delta "$K" "$STEPS" 1e-5
for suite in val longdev; do
    if [[ "$suite" == val ]]; then
        args=(--max_train 8192 --max_test 256 --ks 128 512)
        key=dev
    else
        args=(--max_train 32768 --max_test 512 --ks 512 1024 2048 4096)
        key=long
    fi
    bash scripts/eval_selective.sh "${NAME}_$key" \
        --suite "$suite" "${args[@]}" --n_estimators 2 --no-amp \
        --ckpt "$ROOT/$NAME/step-$STEPS.ckpt" --methods full shared reader_delta reader_pool
done
