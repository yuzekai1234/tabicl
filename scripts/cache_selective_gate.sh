#!/usr/bin/env bash
# Based on scripts/cache_selective.sh. Reuse the long GP16 raw/teacher
# pairs, but run the deployed omitted-memory encoder on K+Q only.
# A800: GPUS=0 bash scripts/cache_selective_gate.sh a176_smoke 1 1
set -euo pipefail

NAME=${1:?fresh name}
TRAIN=${2:?number of synthetic training files}
VAL=${3:?number of independent validation files}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
DATA=/data/yzk/tableicl/graph_enc
OUT="$DATA/rars_$NAME"
LOG=/data/yzk/tabicl/logs/selective/$NAME

[[ "$NAME" =~ ^[a-zA-Z0-9_-]+$ && "$GPUS" =~ ^[0-7](,[0-7])*$ ]] || exit 2
[[ "$TRAIN" =~ ^[1-9][0-9]*$ && "$VAL" =~ ^[1-9][0-9]*$ ]] || exit 2
IFS=, read -r -a ids <<< "$GPUS"
WORLD=${#ids[@]}
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) == "$WORLD" ]] || exit 2
(( TRAIN <= 1024 && VAL <= 16 && TRAIN % WORLD == 0 && VAL % WORLD == 0 )) || exit 2
for split in train val; do
    count=$TRAIN
    if [[ "$split" == val ]]; then count=$VAL; fi
    [[ -f "$DATA/rars_long02_rows/$split/$(printf 'batch_%06d.pt' "$((count-1))")" ]] || exit 2
done
[[ ! -e "$OUT" && ! -e "$LOG" ]] || exit 2
mkdir "$LOG"
trap 'echo $? > "$LOG/exit_code"' EXIT
mkdir "$OUT" "$OUT/train" "$OUT/val"
set -o noclobber
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="$GPUS"
torchrun \
    --standalone \
    --nproc_per_node="$WORLD" \
    scripts/cache_selective_gate.py \
    --name "rars_$NAME" \
    --train "$TRAIN" \
    --val "$VAL" > "$LOG/cache.log" 2>&1
for split in train val; do
    count=$TRAIN
    if [[ "$split" == val ]]; then count=$VAL; fi
    [[ $(find "$OUT/$split" -maxdepth 1 -name 'episode_*.pt' | wc -l) == "$((count * 8))" ]] || exit 3
done
echo DONE >> "$LOG/cache.log"
