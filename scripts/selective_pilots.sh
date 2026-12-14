#!/usr/bin/env bash
# Compare matched frozen-encoder pilots; run with bash scripts/selective_pilots.sh <new-prefix>.
# Same 128 updates, cache prefix, global batch 64, K=128, and 90% KL as a08_static_pilot.
# All student evaluations use the original val splits. Compare against the official
# checkpoint's full outputs from a01_fp32_dev, never against a fine-tuned dense head.
set -euo pipefail
PREFIX=${1:?new experiment prefix}
export GPUS=0,1,2,3,4,5,6,7 SAVE=128
ROOT=/data/yzk/tableicl/checkpoints/rars
STEPS=128
K=128
LR=1e-5
[[ $PREFIX =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
for MODE in shared prefix1 panel transfer_class_0; do
    NAME="${PREFIX}_${MODE}"
    bash scripts/train_selective.sh "$NAME" "$MODE" "$K" "$STEPS" "$LR"
    bash scripts/eval_selective.sh "${NAME}_dev" \
        --suite val --max_train 8192 --max_test 256 --n_estimators 2 --ks 128 512 --no-amp \
        --ckpt "$ROOT/$NAME/step-$STEPS.ckpt" --methods "$MODE" full
done
