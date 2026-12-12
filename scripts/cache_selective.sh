#!/usr/bin/env bash
# Reuse stage-1 GP16 priors with the official v2 encoder. Run on A800 in tabicl.
# Example: GPUS=0,1,2,3,4,5,6,7 bash scripts/cache_selective.sh rows_v1 0 512
# Append a disjoint range via the same command with start=512. Existing files are never replaced.
set -euo pipefail

NAME=rars_${1:?provide a name}
START=${2:?first batch id}
COUNT=${3:?number of source batches}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}
OUT=/data/yzk/tableicl/graph_enc/$NAME
LOG_DIR=/data/yzk/tabicl/logs/selective/cache_${NAME}_$START
VAL=0
PRECISION=${PRECISION:-fp32}
SOURCE_NAME=${SOURCE_NAME:-}
[[ $NAME =~ ^rars_[a-zA-Z0-9_-]+$ && $START =~ ^(0|[1-9][0-9]*)$ && $COUNT =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "$GPUS" =~ ^[0-7](,[0-7])*$ ]] || exit 2
IFS=, read -r -a ids <<< "$GPUS"
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) == "${#ids[@]}" ]] || exit 2
(( START + COUNT <= 10000 )) || exit 2
if (( START == 0 )); then
    # The first range creates a new cache with a disjoint held-out validation set.
    mkdir "$OUT"
    VAL=16
else
    [[ -f "$OUT/train/source_000000.json" ]] || exit 2
fi
mkdir -p "$(dirname "$LOG_DIR")"
mkdir "$LOG_DIR"
trap 'echo $? > "$LOG_DIR/exit_code"' EXIT
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="$GPUS"
torchrun \
    --standalone \
    --nproc_per_node="${#ids[@]}" \
    scripts/cache_selective.py \
    --name "$NAME" \
    --file_start "$START" \
    --count "$COUNT" \
    --precision "$PRECISION" \
    --source_name "$SOURCE_NAME" \
    --val_count "$VAL" > "$LOG_DIR/cache.log" 2>&1
