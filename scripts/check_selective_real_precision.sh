#!/usr/bin/env bash
# Follow-up to check_selective_precision.py on the eight real longdev splits.
# bash scripts/check_selective_real_precision.sh a41_precision --seeds 17
set -euo pipefail
NAME=${1:?fresh run name}
shift
BASE=/data/yzk/tabicl
DIR=$BASE/logs/selective/$NAME
[[ $NAME =~ ^[A-Za-z0-9_]+$ && ! -e "$BASE/results/selective/$NAME" ]] || exit 2
mkdir -p "$BASE/logs/selective"
mkdir "$DIR"
trap 'echo $? > "$DIR/exit_code"' EXIT
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
torchrun \
    --standalone \
    --nproc_per_node=8 \
    scripts/check_selective_real_precision.py \
    --name "$NAME" \
    "$@" > "$DIR/precision.log" 2>&1
