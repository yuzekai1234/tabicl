#!/usr/bin/env bash
# Locked supplement from docs/rars_unified_protocol.md, after stable verification.
# bash scripts/run_rars_union.sh union01 4 4 2
set -eo pipefail
root=/data/yzk/tabicl_branches/rars-improvement/locked
source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
cd "$root"
set -u
run=${1:?run name required}
first=${2:?first GPU required}
count=${3:?number of GPUs required}
workers_per_gpu=${4:?workers per GPU required}
shift 4
[[ $run =~ ^[a-z0-9_]+$ ]] && (( first >= 4 && count > 0 && first + count <= 8 && workers_per_gpu >= 1 && workers_per_gpu <= 4 )) || exit 2
export PYTHONPATH=../vendor:src:.:scripts
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
dest=logs/value/$run
mkdir "$dest"
sha256sum scripts/*rars*.py scripts/run_rars_union.sh > "$dest/source.sha256"
printf '%s\n' "$run $first $count $workers_per_gpu $*" > "$dest/command.txt"
workers=()
for ((w=0; w<count*workers_per_gpu; ++w)); do
    CUDA_VISIBLE_DEVICES=$((first+w%count)) nice -n 10 python -u scripts/study_rars_union.py "$run" "$w" "$@" > "$dest/$w.log" 2>&1 &
    workers+=($!)
done
status=0
for pid in "${workers[@]}"; do
    wait "$pid" || status=1
done
echo "$status" > "$dest/exit"
exit "$status"
