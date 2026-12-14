#!/usr/bin/env bash
# Official A800 reproduction of docs/rars_value_interventions.md. Run under tmux after activating tabicl.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
run=$1
first=$2
count=$3
workers=$4
mode=$5
shift 5
[[ "$run" =~ ^[a-zA-Z0-9_]+$ && "$mode" =~ ^(components|cross)$ ]]
(( first >= 0 && count > 0 && first + count <= 8 && workers > 0 ))
export PYTHONPATH="$root/../vendor:$root/src:$root:$root/scripts"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
export NUMEXPR_NUM_THREADS=1
base=results/value/interventions/runs
mkdir -p "$base" logs/value
mkdir "$base/$run" "logs/value/$run"
sha256sum scripts/*rars_value*.py scripts/*rars_interventions*.py scripts/run_rars_interventions.sh > "$base/$run/source.sha256"
printf '%s\n' "$run $first $count $workers $mode $*" > "$base/$run/command.txt"
pids=()
for (( i=0; i<workers; i++ )); do
    CUDA_VISIBLE_DEVICES=$((first + i % count)) nice -n 12 python -u scripts/audit_rars_interventions.py \
        "$run" "$i" "$mode" "$@" > "logs/value/$run/$i.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit "$failed"
