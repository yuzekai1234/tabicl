#!/usr/bin/env bash
# Derived from run_rars_frame.sh. Use only inside the isolated deployment.
# One kernel lock per result allows heterogeneous jobs to use the next free GPU.
set -eu
source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
ROOT=/data/yzk/tabicl_branches/rars-improvement/locked
cd "$ROOT"
tag=$1
first=$2
card_count=$3
workers=$4
program=$5
shift 5
[[ $tag =~ ^[a-z0-9_]+$ && $program =~ ^[a-z0-9_]+\.py$ ]]
(( first >= 0 && card_count > 0 && first + card_count <= 8 && workers >= 1 && workers <= 5 ))
export PYTHONPATH=../vendor:src:.:scripts PYTHONHASHSEED=0
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export RARS_RESULTS="$ROOT/results/unified/reg" RARS_BENCH=/data/yzk/tableicl/benchmark
export RARS_TALENT=/data/yzk/tabicl_rars_reg_1213/data/talent/data
export TABICL_CHECKPOINT_DIR=/data/yzk/tableicl/checkpoints/verify_selective_20261213_0245 HF_HUB_OFFLINE=1
dir=logs/unified/$tag
mkdir -p "$RARS_RESULTS" logs/unified
mkdir "$dir"
sha256sum scripts/"$program" scripts/_rars*.py > "$dir/sources.sha256"
printf '%q ' "$program" "$@" > "$dir/options"
pids=()
for (( job=0;job<card_count*workers;++job )); do
    export CUDA_VISIBLE_DEVICES=$((job%card_count+first))
    python -u "scripts/$program" "$@" > "$dir/$job.log" 2>&1 &
    pids+=("$!")
done
failures=0
for pid in "${pids[@]}"; do
    wait "$pid" || failures=$((failures+1))
done
echo failures "$failures"
exit "$failures"
