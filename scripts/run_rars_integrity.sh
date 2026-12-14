#!/usr/bin/env bash
# Standalone replay, collected before any previous prediction is opened.
# bash scripts/run_rars_integrity.sh ujreplay01 collect
# bash scripts/run_rars_integrity.sh ujmatch01 compare
set -eo pipefail
source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
ROOT=/data/yzk/tabicl_branches/rars-improvement/locked
cd "$ROOT"
set -u
tag=${1:?unique tag}
action=${2:?collect or compare}
[[ $tag =~ ^[a-z0-9_]+$ && ( $action = collect || $action = compare ) ]]
export PYTHONPATH=../vendor:src:.:scripts PYTHONHASHSEED=0
export MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export RARS_RESULTS="$ROOT/results/unified/reg" RARS_BENCH=/data/yzk/tableicl/benchmark
export RARS_TALENT=/data/yzk/tabicl_rars_reg_1213/data/talent/data
export TABICL_CHECKPOINT_DIR=/data/yzk/tableicl/checkpoints/verify_selective_20261213_0245 HF_HUB_OFFLINE=1
dir=logs/unified/$tag
mkdir "$dir"
sha256sum scripts/{predict,replay}_rars*.py > "$dir/sources.sha256"
pids=()
for i in 0 1; do
    CUDA_VISIBLE_DEVICES=$((4+i)) nice -n 12 python -u scripts/replay_rars.py "$action" "$i" 2 \
        --recipes union > "$dir/c$i.log" 2>&1 &
    pids+=("$!")
    CUDA_VISIBLE_DEVICES=$((6+i)) nice -n 12 python -u scripts/replay_rars_continuous.py "$action" \
        --worker "$i" --workers 2 > "$dir/r$i.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
for f in "$dir"/*.log; do
    tail -n1 "$f"
    if [[ "$action" = compare ]] && ! grep -q '^missing 0$' "$f"; then
        status=1
    fi
done
exit "$status"
