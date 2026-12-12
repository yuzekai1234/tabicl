#!/usr/bin/env bash
# Source: scripts/train_v2_clf_stage2.sh. Generate a GP16 pilot on A800 before
# scaling up: 2k-6k instead of 400-10k to test ratios K/N below the stage-1 range.
# Example: bash scripts/generate_selective_prior.sh long01 128 16
# The file hashes, not merely the seeds, identify the actual draw.
set -euo pipefail

NAME=rars_${1:?fresh experiment name}
TRAIN=${2:-128}
VAL=${3:-16}
JOBS=${JOBS:-24}
DATA=/data/yzk/tableicl/prior/$NAME
LOG=/data/yzk/tabicl/logs/selective/prior_$NAME
MIN_LENGTH=${MIN_LENGTH:-2048}
MAX_LENGTH=${MAX_LENGTH:-6144}
FEATURES=${FEATURES:-100}

[[ "$NAME" =~ ^rars_[a-zA-Z0-9_-]+$ && ! -e "$DATA" && ! -e "$LOG" ]] || exit 2
for value in "$TRAIN" "$VAL" "$JOBS" "$MIN_LENGTH" "$MAX_LENGTH" "$FEATURES"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || exit 2
done
(( MIN_LENGTH < MAX_LENGTH && JOBS <= 64 && FEATURES <= 100 )) || exit 2
mkdir -p "$(dirname "$LOG")"
mkdir "$DATA" "$LOG"
trap 'echo $? > "$LOG/exit_code"' EXIT
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
ulimit -n 65536

generate_split() {
    local split=$1 count=$2 workers=$3
    mkdir "$DATA/$split"
    python -u -m tabicl.prior \
        --save_dir "$DATA/$split" \
        --num_batches "$count" \
        --batch_size 64 \
        --batch_size_per_gp 16 \
        --min_features 1 \
        --max_features "$FEATURES" \
        --max_classes 10 \
        --min_seq_len "$MIN_LENGTH" \
        --max_seq_len "$MAX_LENGTH" \
        --log_seq_len True \
        --min_train_size 0.79 \
        --max_train_size 0.81 \
        --seq_len_per_gp True \
        --prior_type graph_scm \
        --graph_noise False \
        --filter_unpredictable_graphs True \
        --filter_unpredictable_datasets True \
        --allow_act_warping False \
        --min_n_nodes 2 \
        --max_n_nodes 32 \
        --cauchy_dag_offset 0.0 \
        --device cpu \
        --n_jobs "$workers" \
        --num_threads_per_generate 1 > "$LOG/$split.log" 2>&1
    (
        cd "$DATA/$split"
        [[ $(find . -name 'batch_*.pt' | wc -l) == "$count" ]]
        sha256sum batch_*.pt > SHA256SUMS
    )
}

generate_split val "$VAL" "$(( VAL < JOBS ? VAL : JOBS ))"
generate_split train "$TRAIN" "$JOBS"
