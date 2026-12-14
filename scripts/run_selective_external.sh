#!/usr/bin/env bash
# Sources: a263_dev and a272_dev first-call benchmarks, a260 UCI archive manifest.
# On A800 with tabicl active, at the research deployment root, under tmux:
# bash scripts/run_selective_external.sh a286_uci uci 3,4 execute
# bash scripts/run_selective_external.sh a286_again followup 0,1,2,5 execute
# No inference without an explicit fourth argument. Reproduction requires new run names.
set -euo pipefail

NAME=${1:?fresh run name}
STAGE=${2:?uci or followup}
GPUS=${3:?comma separated device IDs}
MODE=${4:-plan}
IFS=, read -ra GPU_LIST <<< "$GPUS"
[[ $# -le 4 && "$NAME" =~ ^[a-zA-Z0-9_-]+$ && "$GPUS" =~ ^[0-7](,[0-7])*$ ]] || exit 2
[[ ${#GPU_LIST[@]} == "$(printf '%s\n' "${GPU_LIST[@]}" | sort -u | wc -l)" ]] || exit 2
[[ "$MODE" == "plan" || "$MODE" == "execute" ]] || exit 2
[[ -f scripts/measure_selective_delivery.py && -f scripts/study_selective_native.py && -d src/tabicl ]] || exit 2

export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONHASHSEED=0
[[ "$STAGE" == "uci" || "$STAGE" == "followup" ]] || exit 2

# Keep the original column+write and output controls. On the secondary
# half-budget repeat the primary, direct subset, original and output-only
# arms. The p-grid is a separate comparison against ordinary sampling.
POINTS=(
    full stock fullblend fullunion
    subset25 only25 baredual25 bareresolution25 dual25 late25 resolution25
    bareunionlate25 bareunionresolve25 bareroot25
    subset50 only50 bareresolution50 dual50
    p25 p35 p40 p50 p55 p65 p70 p80 p90
)
EXEC=()
if [[ "$MODE" == "execute" ]]; then EXEC=(--execute); fi
python -u scripts/measure_selective_delivery.py \
    --name "$NAME" \
    --collection "$STAGE" \
    --devices "${GPU_LIST[@]}" \
    --seeds 17 71 209 \
    --repeats 3 \
    --points "${POINTS[@]}" \
    "${EXEC[@]}"
