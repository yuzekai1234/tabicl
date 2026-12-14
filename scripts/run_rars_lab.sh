#!/usr/bin/env bash
# From run_rars_joint.sh. RARS_LAB_FIRST chooses the allocated four-device block on A800.
# Example: bash scripts/run_rars_lab.sh panel1 12 cache --holdout 541
set -euo pipefail
name=${1:?name}
workers=${2:?workers}
shift 2
first=${RARS_LAB_FIRST:-4}
[[ $first =~ ^(0|4)$ ]]
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
[[ $name =~ ^[a-zA-Z0-9_]+$ && $workers =~ ^(4|8|12|16)$ ]]
mkdir -p results/write logs/write
out="results/write/$name"
mkdir "$out" "$out/tickets" "logs/write/$name"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/../vendor:$root/vendor:$root/src:$root" PYTHONHASHSEED=0
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
sha256sum scripts/*rars*py src/tabicl/_model/*.py > "$out/hashes"
printf 'RARS_LAB=%q RARS_LAB_FIRST=%s bash scripts/run_rars_lab.sh ' "${RARS_LAB:-_rars_lab}" "$first" > "$out/reproduce.sh"
printf '%q ' "$name" "$workers" "$@" >> "$out/reproduce.sh"
printf '\n' >> "$out/reproduce.sh"
printf '%q ' "$name" "$workers" "$@" > "$out/command"
pids=()
for (( i=0; i<workers; i++ )); do
    (
        export CUDA_VISIBLE_DEVICES=$((first+i%4))
        python -u "scripts/${RARS_LAB:-_rars_lab}.py" "$name" "$i" "$@" > "logs/write/$name/$i.log" 2>&1
        echo ok > "$out/$i.ok"
    ) &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
echo "$status" > "$out/exit"
exit "$status"
