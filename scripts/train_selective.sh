#!/usr/bin/env bash
# Derived from scripts/cache_selective.sh and the GP16 stage-1 training recipe.
# Example: bash scripts/train_selective.sh pilot transfer_same_0 128 128 1e-5
# Uses frozen official v2 rows, one 8-task microbatch per GPU. Distill the dense
# teacher instead of pretraining from scratch. Use only inside Conda env tabicl.
set -euo pipefail

NAME=${1:?fresh run name}
MODE=${2:?student method}
K=${3:?active supports}
STEPS=${4:?optimizer steps}
LR=${5:?peak learning rate}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
FIRST=${FIRST:-0}
SAVE=${SAVE:-$STEPS}
VAL_STEPS=${VAL_STEPS:-8}
TEACHER_WEIGHT=${TEACHER_WEIGHT:-0.9}
TEMP=${TEMP:-1.0}
SEED=${SEED:-42}
# Auxiliary readers are trained faster than the pretrained ICL weights.
FREEZE_ICL=${FREEZE_ICL:-False}
READER_LR=${READER_LR:-1e-3}
READER_DEPTHS=${READER_DEPTHS:-3,6,8,10}
READER_WIDTH=${READER_WIDTH:-32}
READER_SCOPE=${READER_SCOPE:-both}
READER_DYNAMIC=${READER_DYNAMIC:-True}
READER_GUIDANCE=${READER_GUIDANCE:-False}
READER_ALIGNMENT=${READER_ALIGNMENT:-False}
FEATURE_LIMIT=${FEATURE_LIMIT:-64}
ACTIVE_SCHEDULE=${ACTIVE_SCHEDULE:-}
DATA=/data/yzk/tableicl
ROOT=/data/yzk/tabicl
ROW_CACHE=${ROW_CACHE:-$DATA/graph_enc/rars_rows_fp32}
CKPT_DIR="$DATA/checkpoints/rars/$NAME"
# A later stage can start from an earlier student in a new directory.
TEACHER=${BASE_CKPT:-$DATA/checkpoints/official/tabicl-classifier-v2-20260212.ckpt}
LOG_DIR="$ROOT/logs/selective/$NAME"

[[ "$NAME" =~ ^[a-zA-Z0-9_-]+$ && "$MODE" =~ ^[a-z0-9_]+$ ]] || exit 2
if [[ "$READER_ALIGNMENT" == True && "$MODE" != reader_delta ]]; then
    echo "Per-layer alignment requires reader_delta." >&2
    exit 2
fi
[[ "$GPUS" =~ ^[0-7](,[0-7])*$ ]] || exit 2
IFS=, read -r -a ids <<< "$GPUS"
WORLD=${#ids[@]}
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) == "$WORLD" ]] || exit 2
[[ $FIRST =~ ^(0|[1-9][0-9]*)$ && $K =~ ^[1-9][0-9]*$ && $STEPS =~ ^[1-9][0-9]*$ ]] || exit 2
[[ $SAVE =~ ^[1-9][0-9]*$ && $VAL_STEPS =~ ^[1-9][0-9]*$ ]] || exit 2
[[ ! -e "$CKPT_DIR" && ! -e "$LOG_DIR" && -f "$TEACHER" && -f scripts/train_selective.py ]] || exit 2
# Eight microbatches per input shard; the validation range is disjoint.
LAST_TRAIN=$(( FIRST + ((STEPS + 7) / 8) * WORLD - 1 ))
LAST_VAL=$(( ((VAL_STEPS + 7) / 8) * WORLD - 1 ))
[[ -f "$ROW_CACHE/train/$(printf 'batch_%06d.pt' "$LAST_TRAIN")" ]] || exit 2
[[ -f "$ROW_CACHE/val/$(printf 'batch_%06d.pt' "$LAST_VAL")" ]] || exit 2
mkdir -p "$(dirname "$LOG_DIR")"
mkdir "$LOG_DIR"
trap 'echo $? > "$LOG_DIR/exit_code"' EXIT
mkdir "$LOG_DIR/swanlab"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="$GPUS"
export PYTHONHASHSEED=0
# Only the student head uses BF16. The frozen encoder and teacher run in FP32.
# Parse the entire launch block before torchrun starts. With a long-running
# job, a later in-place deployment must not be parsed as more shell commands.
# Keep the first log intact even if a run is restarted by mistake.
set -o noclobber
{
    torchrun \
        --standalone \
        --nproc_per_node="$WORLD" \
        scripts/train_selective.py \
        --checkpoint_path "$TEACHER" \
        --only_load_model True \
        --checkpoint_dir "$CKPT_DIR" \
        --save_perm_every "$SAVE" \
        --row_cache "$ROW_CACHE" \
        --first_shard "$FIRST" \
        --val_steps "$VAL_STEPS" \
        --batch_size "$(( WORLD * 8 ))" \
        --micro_batch_size 8 \
        --batch_size_per_gp 16 \
        --max_steps "$STEPS" \
        --amp True \
        --dtype bfloat16 \
        --torch_seed "$SEED" \
        --lr "$LR" \
        --warmup_proportion 0.1 \
        --gradient_clipping 1.0 \
        --weight_decay 0.0 \
        --selective_mode "$MODE" \
        --active_rows "$K" \
        --active_schedule "$ACTIVE_SCHEDULE" \
        --freeze_icl "$FREEZE_ICL" \
        --reader_lr "$READER_LR" \
        --reader_depths "$READER_DEPTHS" \
        --reader_width "$READER_WIDTH" \
        --reader_scope "$READER_SCOPE" \
        --reader_dynamic "$READER_DYNAMIC" \
        --reader_guidance "$READER_GUIDANCE" \
        --reader_alignment "$READER_ALIGNMENT" \
        --feature_limit "$FEATURE_LIMIT" \
        --teacher_weight "$TEACHER_WEIGHT" \
        --teacher_temp "$TEMP" \
        --wandb_log True \
        --wandb_project TabICL-selective \
        --wandb_name "$NAME" \
        --wandb_mode offline \
        --wandb_dir "$LOG_DIR/swanlab"
    exit 0
} > "$LOG_DIR/train.log" 2>&1
