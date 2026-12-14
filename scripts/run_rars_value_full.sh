#!/usr/bin/env bash
# Repeat compare_selective_paper.py probability order on every full fit. Start in the isolated root.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
run=$1
first=$2
workers=$3
shift 3
[[ "$run" =~ ^[a-zA-Z0-9_]+$ ]]
(( workers > 0 && first >= 0 && first + workers <= 8 ))
export PYTHONPATH="$root/../vendor:$root/src:$root:$root/scripts"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
folder="logs/value/$run"
mkdir "$folder"
sha256sum scripts/audit_rars_value_full.py scripts/study_rars_value.py > "$folder/source.sha256"
pids=()
for (( i=0; i<workers; i++ )); do
    CUDA_VISIBLE_DEVICES=$((first+i)) python -u scripts/audit_rars_value_full.py \
        "$i" "$workers" "$@" > "$folder/$i.log" 2>&1 &
    pids+=("$!")
done
for pid in "${pids[@]}"; do
    wait "$pid"
done
