#!/usr/bin/env bash
# Based on train_selective_anchor.sh. Use the real K+Q synthetic cache and
# learn bounded posterior gains. Optionally adapt just the first two blocks.
# Example: CACHE=a176_gate bash scripts/train_selective_gate.sh a177_gate 0 0
set -euo pipefail

NAME=${1:?fresh run name}
BLOCKS=${2:-0}
MATCH=${3:-0}
CACHE=${CACHE:-a176_gate}
ROOT=/data/yzk/tabicl
DATA=/data/yzk/tableicl
ROW_CACHE=$DATA/graph_enc/rars_$CACHE
TEACHER=${BASE_CKPT:-$DATA/checkpoints/official/tabicl-classifier-v2-20260212.ckpt}
CKPT_DIR="$DATA/checkpoints/rars/$NAME"
LOG_DIR="$ROOT/logs/selective/$NAME"

GPUS=${GPUS:-0,1,2,3,4,5,6,7}
FIRST=${FIRST:-0}
STEPS=${STEPS:-192}
SAVE=${SAVE:-$STEPS}
VAL_STEPS=${VAL_STEPS:-6}
SEED=${SEED:-42}
# Match the immutable 1/4, 1/2 and 1/8 budget rotation in the cache.
DIVISORS=${DIVISORS:-4,2,8}
K=${K:-8192}
# Adapt only the initial blocks at a smaller rate than the new adapter.
LR=${LR:-0.00001}
READER_LR=${READER_LR:-0.003}
READER_WIDTH=${READER_WIDTH:-48}
OBSERVE=${OBSERVE:-2}
RELATIVE_LIMIT=${RELATIVE_LIMIT:-0.5}
# Keep a direct supervised objective as well as the full teacher target.
TEACHER_WEIGHT=${TEACHER_WEIGHT:-0.5}

[[ $NAME =~ ^[a-zA-Z0-9_-]+$ && $CACHE =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
[[ $BLOCKS =~ ^(0|[1-9][0-9]*)$ && $MATCH =~ ^[0-9]+([.][0-9]+)?$ ]] || exit 2
[[ $DIVISORS =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ && $GPUS =~ ^[0-7](,[0-7])*$ ]] || exit 2
[[ $FIRST =~ ^(0|[1-9][0-9]*)$ && $K =~ ^[1-9][0-9]*$ && $STEPS =~ ^[1-9][0-9]*$ ]] || exit 2
[[ $SAVE =~ ^[1-9][0-9]*$ && $VAL_STEPS =~ ^[1-9][0-9]*$ && $OBSERVE =~ ^[1-9][0-9]*$ ]] || exit 2
[[ ! -e "$CKPT_DIR" && ! -e "$LOG_DIR" && -f "$TEACHER" && -f scripts/train_selective_gate.py ]] || exit 2
IFS=, read -r -a ids <<< "$GPUS"
WORLD=${#ids[@]}
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) == "$WORLD" ]] || exit 2
FREEZE=True
if (( BLOCKS > 0 )); then FREEZE=False; fi
LAST_TRAIN=$(( FIRST * 8 + STEPS * WORLD - 1 ))
LAST_VAL=$(( VAL_STEPS * WORLD - 1 ))
[[ -f "$ROW_CACHE/train/$(printf 'episode_%06d.pt' "$LAST_TRAIN")" ]] || exit 2
[[ -f "$ROW_CACHE/val/$(printf 'episode_%06d.pt' "$LAST_VAL")" ]] || exit 2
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
        scripts/train_selective_gate.py \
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
        --selective_mode posterior_gate \
        --active_rows "$K" \
        --freeze_icl "$FREEZE" \
        --reader_lr "$READER_LR" \
        --reader_width "$READER_WIDTH" \
        --anchor_divisors "$DIVISORS" \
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
