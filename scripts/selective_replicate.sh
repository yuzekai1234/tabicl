#!/usr/bin/env bash
# Replicate the successful a15_delta -> a30_long schedule at another seed.
# Keep GP16 priors, a fixed real evaluation seed and no changes to the base.
# A800-80G-8 in tabicl: bash scripts/selective_replicate.sh a42_seed 113
set -euo pipefail
RUN=${1:?new run prefix}
export SEED=${2:?alternative training seed}
ROOT=/data/yzk/tableicl
OUTPUT=$ROOT/checkpoints/rars
export GPUS=0,1,2,3,4,5,6,7
export MODE=reader_delta FREEZE_ICL=True
export FIRST=0 TEACHER_WEIGHT=0.9 READER_DEPTHS=3,6,8,10
export READER_WIDTH=32 READER_SCOPE=both READER_DYNAMIC=True READER_GUIDANCE=False READER_ALIGNMENT=False
export ACTIVE_SCHEDULE=""
export BASE_CKPT=$ROOT/checkpoints/official/tabicl-classifier-v2-20260212.ckpt
export ROW_CACHE=$ROOT/graph_enc/rars_rows_fp32

[[ $RUN =~ ^[a-zA-Z0-9_-]+$ && $SEED =~ ^[1-9][0-9]*$ && $SEED != 42 ]] || exit 2
[[ ! -e "${OUTPUT}/${RUN}_base" && ! -e "${OUTPUT}/${RUN}_adapt" ]] || exit 2
[[ -f $BASE_CKPT && -f "$ROW_CACHE/train/batch_002047.pt" ]] || exit 2
[[ -f "$ROOT/graph_enc/rars_long02_rows/train/batch_001023.pt" ]] || exit 2

# Same training duration and budget as the first seed. Only evaluate the end
# points here so the choice of checkpoint is independent of the second seed.
STEPS=2048 SAVE=2048 K=128 READER_LR=0.002 bash scripts/selective_validate_scale.sh "${RUN}_base"
export BASE_CKPT=$OUTPUT/${RUN}_base/step-2048.ckpt
export ROW_CACHE=$ROOT/graph_enc/rars_long02_rows
STEPS=1024 SAVE=1024 K=256 READER_LR=0.0004 bash scripts/selective_adapt_long.sh "${RUN}_adapt"

# Fixed view seed and K match a36_controls. Pair the two seeds' final
# checkpoints on identical longdev inputs and budgets.
for item in "${RUN}_adapt" a30_long; do
    bash scripts/eval_selective.sh "${RUN}_compare_$item" \
        --suite longdev --max_train 32768 --max_test 2048 --n_estimators 4 --no-amp \
        --sample_seed 17 --vary_view_seed --ks 4096 8192 \
        --ckpt "$OUTPUT/$item/step-1024.ckpt" \
        --methods full reader_cycle reader_cycle_pool subset_cycle_pool reader_cycle_guided_raw
done
