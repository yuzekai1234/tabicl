#!/usr/bin/env bash
# Source: a219_wall. Replace the active fraction with absolute limits down to 512.
# A800 only, conda tabicl, from the deployment root: bash scripts/run_selective_fixed.sh a225_fixed 0
# An accuracy stress test. Use timed native grids for latency, not these iterations.
set -euo pipefail

NAME=${1:?fresh experiment name}
DEVICES=${2:-0}
IFS=, read -ra GPU_LIST <<< "$DEVICES"
[[ "$NAME" =~ ^[a-zA-Z0-9_-]+$ && "$DEVICES" =~ ^[0-7](,[0-7])*$ ]] || exit 2
[[ ${#GPU_LIST[@]} == "$(printf '%s\n' "${GPU_LIST[@]}" | sort -u | wc -l)" ]] || exit 2
[[ -f scripts/queue_selective_transfer.py && -d src/tabicl ]] || exit 2

SEEDS=(17 71 209)
SIZES=(512 1024 2048 4096 8192)
POINTS=(t1_codes_first/1/0 a1_sample_codespaired_4096_first/1/f25 a1_sample_codespaired_4096_first/1/bp1250)
for k in "${SIZES[@]}"; do
    for m in a1_sample_codespaired_4096_first a1_sample_codespairedshift_4096_first \
             a1_sample_codescut_4096_first t1_codessample_first; do
        POINTS+=("$m/1/$k")
    done
done
python -u scripts/queue_selective_transfer.py \
    --name "$NAME" \
    --suites longdev \
    --cases long/16384/0 \
    --mode amp \
    --devices "${GPU_LIST[@]}" \
    --sample_seeds "${SEEDS[@]}" \
    --points "${POINTS[@]}" \
    --execute
