#!/usr/bin/env bash
# Follow-up to selective_feature.sh. The backbone and the neighborhood index
# have no trained network weights. Fit only a class-symmetric readout of the
# K-row logits and label evidence from the N-row and K-row neighborhoods.
# A800-80G-8: bash scripts/selective_fusion.sh a47_fusion
set -euo pipefail
NAME=${1:?unused experiment name}
ROOT=/data/yzk/tableicl/checkpoints/rars
export GPUS=0,1,2,3,4,5,6,7
export FREEZE_ICL=True READER_LR=${READER_LR:-0.003} READER_WIDTH=${READER_WIDTH:-32}
export TEACHER_WEIGHT=${TEACHER_WEIGHT:-0.9}
K=${K:-128}
STEPS=${STEPS:-256}
export SAVE=${SAVE:-$STEPS}
[[ $NAME =~ ^[A-Za-z0-9_-]+$ && ! -e "$ROOT/$NAME" ]] || exit 2
[[ $K =~ ^[1-9][0-9]*$ && $STEPS =~ ^[1-9][0-9]*$ && $READER_WIDTH =~ ^[1-9][0-9]*$ ]] || exit 2
bash scripts/train_selective.sh "$NAME" reader_fusion "$K" "$STEPS" 1e-5
CKPT=$ROOT/$NAME/step-$STEPS.ckpt
methods=(full subset_cycle subset_cycle_pool subset_cycle_nca reader_fusion reader_fusion_pool
         reader_fusion_delta reader_fusion_nca)
bash scripts/eval_selective.sh "${NAME}_dev" \
    --suite val --max_train 8192 --max_test 256 --ks 128 512 --n_estimators 2 --no-amp \
    --sample_seed 17 --vary_view_seed --ckpt "$CKPT" --methods "${methods[@]}"
bash scripts/eval_selective.sh "${NAME}_long" \
    --suite longdev --max_train 32768 --max_test 2048 --ks 4096 8192 --n_estimators 4 --no-amp \
    --sample_seed 17 --vary_view_seed --ckpt "$CKPT" --methods "${methods[@]}"
