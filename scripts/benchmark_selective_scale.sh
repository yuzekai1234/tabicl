#!/usr/bin/env bash
# Based on eval_selective.sh, with complete tables assigned by raw cost estimates.
# GPUS=0,1,2,3,4,5,6,7 bash scripts/benchmark_selective_scale.sh scale01 \
#     --suite longdev --points dense/1/0 p4_cover_top2/1/f75 --timed --repeats 3
set -euo pipefail

GPUS=${GPUS:-0}
ROOT=/data/yzk/tabicl
NAME=${1:?provide a fresh run name}
shift
IFS=, read -r -a ids <<< "$GPUS"
[[ "$NAME" =~ ^[a-zA-Z0-9_-]+$ && "$GPUS" =~ ^[0-7](,[0-7])*$ ]] || exit 2
[[ $(printf '%s\n' "${ids[@]}" | sort -u | wc -l) == "${#ids[@]}" ]] || exit 2
[[ -f scripts/benchmark_selective_scale.py && -d src/tabicl ]] || exit 2
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
LOG_DIR="$ROOT/logs/selective/$NAME"
mkdir -p "$ROOT/logs/selective"
mkdir "$LOG_DIR"
printf '%q ' "$0" "$NAME" "$@" > "$LOG_DIR/args"
printf '\nGPUS=%s\n' "$GPUS" >> "$LOG_DIR/args"

pids=()
for i in "${!ids[@]}"; do
    CUDA_VISIBLE_DEVICES="${ids[i]}" python -u scripts/benchmark_selective_scale.py \
        --name "$NAME" --shards "${#ids[@]}" --shard "$i" "$@" > "$LOG_DIR/$i.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
echo "$failed" > "$LOG_DIR/exit_code"
exit "$failed"
