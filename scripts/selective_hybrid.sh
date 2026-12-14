#!/usr/bin/env bash
# Same 256-step pilot as a13_delta_pilot. Compare a direct term that vanishes
# at K=N and a range of K/N ratios. Run: bash scripts/selective_hybrid.sh a20
set -euo pipefail
PREFIX=${1:?new name}
export GPUS=0,1,2,3,4,5,6,7
export FREEZE_ICL=True READER_LR=0.002 SAVE=256
ROOT=/data/yzk/tableicl/checkpoints/rars
[[ $PREFIX =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2

for variant in hybrid_fixed delta_range hybrid_range; do
    NAME="${PREFIX}_${variant}"
    MODE=reader_${variant%_*}
    export ACTIVE_SCHEDULE=""
    if [[ $variant == *_range ]]; then
        # Include small fractions (long-support regime) and moderate fractions.
        export ACTIVE_SCHEDULE=32,64,128,256
    fi
    bash scripts/train_selective.sh "$NAME" "$MODE" 128 256 1e-5
    bash scripts/eval_selective.sh "${NAME}_dev" \
        --suite val --max_train 8192 --max_test 256 --n_estimators 2 --ks 128 512 --no-amp \
        --ckpt "$ROOT/$NAME/step-256.ckpt" --methods "$MODE" reader_cells reader_conflict full
done
