#!/usr/bin/env bash
# Based on scripts/train_selective.sh. Keep the GP16 cache layout and equal
# eight-task batches. Run on A800 in an initialized tabicl environment.
# Example: STEPS=256 bash scripts/train_selective_anchor.sh a85_pilot keys 0 0
set -euo pipefail

NAME=${1:?fresh run name}
GEOMETRY=${2:-keys}
BLOCKS=${3:-0}
MATCH=${4:-0}
ROOT=/data/yzk/tabicl
DATA=/data/yzk/tableicl
ROW_CACHE=${ROW_CACHE:-$DATA/graph_enc/rars_rows_fp32}
TEACHER=${BASE_CKPT:-$DATA/checkpoints/official/tabicl-classifier-v2-20260212.ckpt}
CKPT_DIR="$DATA/checkpoints/rars/$NAME"
LOG_DIR="$ROOT/logs/selective/$NAME"

GPUS=${GPUS:-0,1,2,3,4,5,6,7}
FIRST=${FIRST:-0}
STEPS=${STEPS:-256}
SAVE=${SAVE:-$STEPS}
VAL_STEPS=${VAL_STEPS:-8}
SEED=${SEED:-42}
# Rotate fractions at fixed preprocessing and row features.
DIVISORS=${DIVISORS:-4,2,8}
K=${K:-4096}
# Adapt only the initial blocks at a smaller rate than the new adapter.
LR=${LR:-0.00001}
READER_LR=${READER_LR:-0.001}
READER_WIDTH=${READER_WIDTH:-96}
OBSERVE=${OBSERVE:-2}
FEATURE_ONLY=${FEATURE_ONLY:-False}
RELATIVE_LIMIT=${RELATIVE_LIMIT:-0}
TEACHER_WEIGHT=${TEACHER_WEIGHT:-0.9}

[[ $NAME =~ ^[a-zA-Z0-9_-]+$ && $GEOMETRY =~ ^(keys|raw)$ ]] || exit 2
[[ $BLOCKS =~ ^(0|[1-9][0-9]*)$ && $MATCH =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 2
[[ $DIVISORS =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ && $GPUS =~ ^[0-7](,[0-7])*$ ]] || exit 2
[[ $FIRST =~ ^(0|[1-9][0-9]*)$ && $K =~ ^[1-9][0-9]*$ && $STEPS =~ ^[1-9][0-9]*$ ]] || exit 2
[[ $SAVE =~ ^[1-9][0-9]*$ && $VAL_STEPS =~ ^[1-9][0-9]*$ && $OBSERVE =~ ^[1-9][0-9]*$ ]] || exit 2
[[ ! -e "$CKPT_DIR" && ! -e "$LOG_DIR" && -f "$TEACHER" && -f scripts/train_selective_anchor.py ]] || exit 2
IFS=, read -r -a ids <<< "$GPUS"
WORLD=${#ids[@]}
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) == "$WORLD" ]] || exit 2
FREEZE=True
if (( BLOCKS > 0 )); then FREEZE=False; fi
LAST_TRAIN=$(( FIRST + ((STEPS + 7) / 8) * WORLD - 1 ))
LAST_VAL=$(( ((VAL_STEPS + 7) / 8) * WORLD - 1 ))
[[ -f "$ROW_CACHE/train/$(printf 'batch_%06d.pt' "$LAST_TRAIN")" ]] || exit 2
[[ -f "$ROW_CACHE/val/$(printf 'batch_%06d.pt' "$LAST_VAL")" ]] || exit 2
mkdir -p "$(dirname "$LOG_DIR")"
mkdir "$LOG_DIR"
trap 'echo $? > "$LOG_DIR/exit_code"' EXIT
mkdir "$LOG_DIR/swanlab"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="$GPUS" PYTHONHASHSEED=0
set -o noclobber
{
    torchrun \
        --standalone \
        --nproc_per_node="$WORLD" \
        scripts/train_selective_anchor.py \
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
        --selective_mode "anchor_$GEOMETRY" \
        --active_rows "$K" \
        --freeze_icl "$FREEZE" \
        --reader_lr "$READER_LR" \
        --reader_width "$READER_WIDTH" \
        --anchor_divisors "$DIVISORS" \
        --anchor_geometry "$GEOMETRY" \
        --anchor_feature_only "$FEATURE_ONLY" \
        --anchor_relative_limit "$RELATIVE_LIMIT" \
        --anchor_adapt_blocks "$BLOCKS" \
        --anchor_observe "$OBSERVE" \
        --anchor_state_weight "$MATCH" \
        --teacher_weight "$TEACHER_WEIGHT" \
        --teacher_temp 1.0 \
        --wandb_log True \
        --wandb_project TabICL-selective \
        --wandb_name "$NAME" \
        --wandb_mode offline \
        --wandb_dir "$LOG_DIR/swanlab"
    exit 0
} > "$LOG_DIR/train.log" 2>&1
