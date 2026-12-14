#!/usr/bin/env bash
# Controlled development only. Reuses all six original training-panel draws.
# bash scripts/run_rars_conditional_kernel.sh qcondk first
# bash scripts/run_rars_conditional_kernel.sh qcondkb repeat
set -eo pipefail
source /home/yzk/miniconda3/etc/profile.d/conda.sh
conda activate tabicl
ROOT=/data/yzk/tabicl_branches/rars-improvement/locked
cd "$ROOT"
set -u
tag=${1:?name}
mode=conditional_kernel
panel=${2:?first or repeat}
[[ $tag =~ ^[a-z0-9_]+$ && $mode =~ ^[a-z0-9_]+$ ]]
if [[ $panel == first ]]; then
    split=bins
    evidence=bbank
    pop=population
    shell=shells
elif [[ $panel == repeat ]]; then
    split=repbin
    evidence=repbank
    pop=reppop
    shell=rnested
else
    exit 2
fi
export RARS_LAB_FIRST=4 RARS_LAB=study_rars_conditional_kernel
for i in 1 2 3; do
    job=$tag$i
    test ! -e "results/write/$job"
    nice -n 14 bash scripts/run_rars_lab.sh "$job" 4 conditional_kernel \
        --panel "$split$i" --evidence "$evidence$i" --args "$pop$i" "$shell$i" "$mode" \
        --offset "$(((i-1)*71))" --source GC+NV+EBH+R:sqrt >"logs/$job.log" 2>&1
    if grep -q '"error":' results/write/"$job"/part_*.jsonl; then
        echo "review $job"
        exit 1
    fi
    echo "verified $job"
done
