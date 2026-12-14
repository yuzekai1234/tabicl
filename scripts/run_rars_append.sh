#!/usr/bin/env bash
# Post-main feature addition checks in docs/rars_value_appendix_protocol.md.
# bash scripts/run_rars_append.sh add00 0 8
set -eo pipefail
root=/data/yzk/tabicl_branches/rars-improvement/locked
source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
cd "$root"
set -u
run=${1:?run name required}
first=${2:?first GPU required}
count=${3:?number of GPUs required}
shift 3
[[ $run =~ ^[a-z0-9_]+$ ]] && (( first >= 0 && count > 0 && first + count <= 8 )) || exit 2
export PYTHONPATH=../vendor:src:.:scripts
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
dest=logs/value/$run
mkdir "$dest"
sha256sum scripts/*rars_value*.py scripts/audit_rars_append.py scripts/run_rars_append.sh > "$dest/hashes"
printf '%s\n' "$run $first $count $*" > "$dest/command.txt"
workers=()
for ((w=0; w<count; ++w)); do
    CUDA_VISIBLE_DEVICES=$((first+w)) nice -n 10 python -u scripts/audit_rars_append.py "$run" "$w" "$@" > "$dest/$w.log" 2>&1 &
    workers+=($!)
done
status=0
for pid in "${workers[@]}"; do
    wait "$pid" || status=1
done
echo "$status" > "$dest/exit"
exit "$status"
