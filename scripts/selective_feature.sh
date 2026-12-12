#!/usr/bin/env bash
# Metric-encoder pilot based on a13_delta_pilot. A800-80G-8 in tabicl:
#   bash scripts/selective_feature.sh a34_features query
#   bash scripts/selective_feature.sh a34_both both
# The second experiment keeps the split and query path fixed and additionally
# conditions the K active support trajectories on full feature evidence.
# Unlike the residual reader, this recomputes only K active encodings from
# the aligned raw prior. The same frozen full teacher still provides logits.
set -euo pipefail

NAME=${1:?fresh name}
export READER_SCOPE=${2:-query}
ROOT=/data/yzk/tableicl/checkpoints/rars
export GPUS=0,1,2,3,4,5,6,7
export FEATURE_LIMIT=${FEATURE_LIMIT:-64}
export FREEZE_ICL=True READER_LR=${READER_LR:-0.002}
export READER_DEPTHS=3,6,8,10
K=${K:-128}
STEPS=${STEPS:-256}

[[ $NAME =~ ^[a-zA-Z0-9_-]+$ && ! -e $ROOT/$NAME ]] || exit 2
[[ $READER_SCOPE == query || $READER_SCOPE == both ]] || exit 2
[[ $FEATURE_LIMIT =~ ^[1-9][0-9]*$ ]] && (( FEATURE_LIMIT <= 128 )) || exit 2
bash scripts/train_selective.sh "$NAME" reader_features "$K" "$STEPS" 1e-5
CKPT=$ROOT/$NAME/step-$STEPS.ckpt
bash scripts/eval_selective.sh "${NAME}_dev" \
    --suite val --max_train 8192 --max_test 256 --ks 128 512 --n_estimators 2 --no-amp \
    --ckpt "$CKPT" --methods full subset shared reader_features reader_uniform
bash scripts/eval_selective.sh "${NAME}_long" \
    --suite longdev --max_train 32768 --max_test 512 --ks 512 1024 2048 4096 --n_estimators 2 --no-amp \
    --ckpt "$CKPT" --methods full subset shared reader_features reader_uniform
