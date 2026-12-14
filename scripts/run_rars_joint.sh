#!/usr/bin/env bash
# Based on compare_selective_paper.py. Run only on A800, e.g. bash scripts/run_rars_joint.sh confirm final 16
set -euo pipefail
name=${1:?fresh output name}
mode=${2:?dev or final}
workers=${3:-8}
cd "$(dirname "$0")/.."
[[ $name =~ ^[a-zA-Z0-9_]+$ && $mode =~ ^(dev|final)$ && $workers =~ ^(4|8|12|16)$ ]]
mkdir "results/$name" "logs/$name"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/../vendor:$PWD/vendor:$PWD/src:$PWD" PYTHONHASHSEED=0
export MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
sha256sum scripts/*.py src/tabicl/_model/*.py src/tabicl/selective/*.py src/tabicl/_sklearn/*.py > "results/$name/hashes"
pids=()
for (( i=0; i<workers; i++ )); do
    (
        export CUDA_VISIBLE_DEVICES=$(( 4 + i%4 ))
        python -u "scripts/${RARS_RUNNER:-study_rars_joint}.py" "$name" "$mode" "$i" "$workers" > "logs/$name/$i.log" 2>&1
        echo ok > "results/$name/$i.ok"
    ) &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
exit "$status"
