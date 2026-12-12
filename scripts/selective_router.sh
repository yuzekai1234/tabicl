#!/usr/bin/env bash
# Based on selective_fusion.sh. Learn the region weights before the expensive
# contexts are run. Only the router receives gradients. Dense supervision and
# the original labels enter the loss only. No downstream updates at inference.
# A800-80G-8, conda tabicl: bash scripts/selective_router.sh a57_router
set -euo pipefail

NAME=${1:?fresh run name}
ROOT=/data/yzk/tableicl/checkpoints/rars
K=${K:-256}
STEPS=${STEPS:-256}
export GPUS=0,1,2,3,4,5,6,7
export FREEZE_ICL=True READER_LR=${READER_LR:-0.003} READER_WIDTH=${READER_WIDTH:-32}
export TEACHER_WEIGHT=${TEACHER_WEIGHT:-0.9}
export SAVE=${SAVE:-$STEPS}
[[ $NAME =~ ^[a-zA-Z0-9_-]+$ && ! -e "$ROOT/$NAME" ]] || exit 2
[[ $K =~ ^[1-9][0-9]*$ && $STEPS =~ ^[1-9][0-9]*$ && $READER_WIDTH =~ ^[1-9][0-9]*$ ]] || exit 2
CKPT=$ROOT/$NAME/step-$STEPS.ckpt
shared=(--sample_seed 17 --vary_view_seed --no-amp --ckpt "$CKPT")
regional=(full compact_region4_plain compact_region4_plain_hard reader_router_regional_soft
          reader_router_regional_hard reader_router_regional_top2 reader_router_regional_mass90)
single=(full single4_plain_soft single4_plain_hard single4_plain_top2 single4_plain_mass90
        reader_router_single_soft reader_router_single_hard reader_router_single_top2 reader_router_single_mass90)
# Maintain fixed controls and measure transfer on both the ordinary and the long development tasks.
{
    bash scripts/train_selective.sh "$NAME" reader_router "$K" "$STEPS" 1e-5
    bash scripts/eval_selective.sh "${NAME}_dev" \
        --suite val --max_train 8192 --max_test 256 --ks 128 512 --n_estimators 4 \
        "${shared[@]}" --methods "${regional[@]}"
    bash scripts/eval_selective.sh "${NAME}_one" \
        --suite longdev --max_train 32768 --max_test 2048 --ks 4096 8192 --n_estimators 1 \
        "${shared[@]}" --methods "${single[@]}"
    bash scripts/eval_selective.sh "${NAME}_four" \
        --suite longdev --max_train 32768 --max_test 2048 --ks 8192 12288 --n_estimators 4 \
        "${shared[@]}" --methods "${regional[@]}"
}
